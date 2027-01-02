//! The analysed windows and their FFTs: the one window of a plain spectrum, or Multi-FFT's layers.
//!
//! **Multi-FFT.** Layer k (k = 1 … L) windows the newest `1024·2^(k−1)` samples; short windows
//! react fast, long ones resolve close tones, and the output is their average on one grid.
//! With Hop-Scaled refresh (`hop_scaled`), layers 4, 5, and 6 transform every 2nd, 4th, and 8th
//! analysis with staggered phases so no analysis transforms two long layers at once.

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::axis::{Axis, Warp};
use super::fft::RealFft;
use super::isa::{Isa, kernel};
use super::window::Window;
use super::{Aggregation, Interpolation, MultiFft};

/// Hop-Scaled refresh's turns for layers 4, 5, and 6: every `period`th analysis, at `phase`.
const HOP_SCALED: [(u64, u64); 3] = [(2, 1), (4, 0), (8, 2)];

/// Runs the tasks of one analysis (the transforms of its Multi-FFT layers): in order on the
/// caller's thread ([`SerialLayerRunner`]), or across threads a caller lends. The output is bit
/// for bit identical regardless of runner scheduling.
pub trait LayerRunner {
    /// Calls `task(index)` for every index in `0..task_count`, in any order and on any threads,
    /// and returns once every call has returned.
    fn run_layer_tasks(&self, task_count: usize, task: &(dyn Fn(usize) + Sync));
}

impl<F> LayerRunner for F
where
    F: Fn(usize, &(dyn Fn(usize) + Sync)),
{
    fn run_layer_tasks(&self, task_count: usize, task: &(dyn Fn(usize) + Sync)) {
        self(task_count, task);
    }
}

/// The [`LayerRunner`] without threads: every task in order, on the caller's thread.
#[derive(Clone, Copy, Debug, Default)]
pub struct SerialLayerRunner;

impl LayerRunner for SerialLayerRunner {
    fn run_layer_tasks(&self, task_count: usize, task: &(dyn Fn(usize) + Sync)) {
        for index in 0..task_count {
            task(index);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Nothing,
    Silence,
    Magnitudes,
}

struct Layer {
    window: Window,
    fft: RealFft,
    magnitudes: Vec<f32>,
    period: u64,
    phase: u64,
    state: Held,
    group: usize,
    transformed_this_analysis: bool,
}

impl Layer {
    fn has_its_turn(&self, analysis: u64) -> bool {
        self.period == 1 || self.state == Held::Nothing || analysis % self.period == self.phase
    }

    fn transform(&mut self, isa: Isa, samples: &[f32], skip_silence: bool) {
        let len = self.window.len();
        let take = samples.len().min(len);
        let newest = &samples[samples.len() - take..];
        if skip_silence && newest.iter().all(|&s| s == 0.0) {
            self.state = Held::Silence;
            self.transformed_this_analysis = false;
            return;
        }
        let input = self.fft.input_mut();
        let (head, tail) = input.split_at_mut(len);
        let (silence, live) = head.split_at_mut(len - take);
        silence.fill(0.0);
        self.window.apply(isa, newest, live);
        tail.fill(0.0);
        self.fft.magnitudes(isa, &mut self.magnitudes);
        self.state = Held::Magnitudes;
        self.transformed_this_analysis = true;
    }
}

struct LayerGroup {
    layers: Range<usize>,
    warp: Warp,
    sum: Vec<f32>,
    warped: Vec<f32>,
    keeps_its_warp: bool,
    warped_state: Option<bool>,
    adds_this_analysis: bool,
}

impl LayerGroup {
    fn sum_and_warp(&mut self, isa: Isa, layers: &[Layer], output: &mut [f32]) {
        let Self {
            warp,
            sum,
            warped,
            warped_state,
            adds_this_analysis,
            ..
        } = self;
        let mut holding = layers
            .iter()
            .filter(|layer| layer.state == Held::Magnitudes);
        let added = if let Some(first) = holding.next() {
            let summed: &[f32] = if sum.is_empty() {
                &first.magnitudes
            } else {
                sum.copy_from_slice(&first.magnitudes);
                for layer in holding {
                    accumulate(isa, &layer.magnitudes, sum);
                }
                sum
            };
            let destination = if warped.is_empty() {
                output
            } else {
                warped.as_mut_slice()
            };
            warp.apply(isa, summed, destination);
            true
        } else {
            false
        };
        *warped_state = Some(added);
        *adds_this_analysis = added;
    }
}

const _: () = {
    const fn layers_and_groups_cross_threads<L: Send + Sync, G: Send>() {}
    layers_and_groups_cross_threads::<Layer, LayerGroup>();
};

pub(super) struct Layers {
    layers: Vec<Layer>,
    groups: Vec<LayerGroup>,
    task_layers: Vec<usize>,
    task_taken: Vec<AtomicBool>,
    tasks_left_of_group: Vec<AtomicUsize>,
    skip_silence: bool,
    computed: usize,
    first_fresh: bool,
    hop_scaled: bool,
    analyses: u64,
}

impl Layers {
    pub(super) fn new(
        windows: Vec<(Window, usize)>,
        axis: &Axis,
        sample_rate: f32,
        (interpolation, aggregation): (Interpolation, Aggregation),
        hop_scaled: bool,
    ) -> Self {
        let count = windows.len();
        let mut layers: Vec<Layer> = Vec::with_capacity(count);
        let mut groups: Vec<LayerGroup> = Vec::new();
        for (k, (window, fft_size)) in windows.into_iter().enumerate() {
            let (period, phase) = match k.checked_sub(MultiFft::FIRST_HOP_SCALED_LAYER - 1) {
                Some(slow) if hop_scaled => HOP_SCALED.get(slow).copied().unwrap_or((1, 0)),
                _ => (1, 0),
            };
            let fft = match (layers.last(), groups.last_mut()) {
                (Some(previous), Some(group)) if previous.fft.size() == fft_size => {
                    group.layers.end = k + 1;
                    previous.fft.another_sharing_its_plan()
                }
                _ => {
                    groups.push(LayerGroup {
                        layers: k..k + 1,
                        warp: Warp::new(axis, sample_rate, fft_size, interpolation, aggregation),
                        sum: Vec::new(),
                        warped: Vec::new(),
                        keeps_its_warp: false,
                        warped_state: None,
                        adds_this_analysis: false,
                    });
                    RealFft::new(fft_size)
                }
            };
            layers.push(Layer {
                window,
                fft,
                magnitudes: vec![0.0; fft_size / 2 + 1],
                period,
                phase,
                state: Held::Nothing,
                group: groups.len() - 1,
                transformed_this_analysis: false,
            });
        }
        for (g, group) in groups.iter_mut().enumerate() {
            let members = &layers[group.layers.clone()];
            if members.len() > 1 {
                group.sum = vec![0.0; members[0].magnitudes.len()];
            }
            if g > 0 {
                group.warped = vec![0.0; axis.bins];
                group.keeps_its_warp = members.iter().all(|layer| layer.period > 1);
            }
        }
        Self {
            task_layers: Vec::with_capacity(count),
            task_taken: (0..count).map(|_| AtomicBool::new(false)).collect(),
            tasks_left_of_group: groups.iter().map(|_| AtomicUsize::new(0)).collect(),
            skip_silence: count > 1,
            computed: 0,
            first_fresh: false,
            hop_scaled: hop_scaled && layers.iter().any(|layer| layer.period > 1),
            analyses: 0,
            layers,
            groups,
        }
    }

    pub(super) fn hop_scaled(&self) -> bool {
        self.hop_scaled
    }

    pub(super) fn warp(&self) -> &Warp {
        &self
            .groups
            .last()
            .unwrap_or_else(|| unreachable!("a plan has at least one window"))
            .warp
    }

    pub(super) fn first_window(&self) -> &Window {
        &self.layers[0].window
    }

    pub(super) fn first_magnitudes(&self) -> Option<&[f32]> {
        let first = &self.groups[0];
        self.first_fresh.then(|| {
            if first.sum.is_empty() {
                self.layers[first.layers.start].magnitudes.as_slice()
            } else {
                first.sum.as_slice()
            }
        })
    }

    pub(super) fn first_fft_size(&self) -> usize {
        self.layers[0].fft.size()
    }

    pub(super) fn count(&self) -> usize {
        self.layers.len()
    }

    pub(super) fn computed(&self) -> usize {
        self.computed
    }

    pub(super) fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.state = Held::Nothing;
            layer.transformed_this_analysis = false;
        }
        for group in &mut self.groups {
            group.warped_state = None;
            group.adds_this_analysis = false;
        }
        self.analyses = 0;
        self.computed = 0;
        self.first_fresh = false;
    }

    pub(super) fn analyze(
        &mut self,
        isa: Isa,
        samples: &[f32],
        output: &mut [f32],
        runner: &dyn LayerRunner,
    ) {
        let analysis = self.analyses;
        self.analyses = self.analyses.wrapping_add(1);

        self.task_layers.clear();
        for left in &mut self.tasks_left_of_group {
            *left.get_mut() = 0;
        }
        for (k, layer) in self.layers.iter().enumerate().rev() {
            if layer.has_its_turn(analysis) {
                self.task_layers.push(k);
                *self.tasks_left_of_group[layer.group].get_mut() += 1;
            }
        }
        for taken in &mut self.task_taken {
            *taken.get_mut() = false;
        }
        for (group, left) in self.groups.iter_mut().zip(&mut self.tasks_left_of_group) {
            group.adds_this_analysis = false;
            if *left.get_mut() > 0 {
                continue;
            }
            match group.warped_state {
                Some(added) if group.keeps_its_warp => group.adds_this_analysis = added,
                _ => group.sum_and_warp(isa, &self.layers[group.layers.clone()], output),
            }
        }

        let task_count = self.task_layers.len();
        {
            let tasks = LayerTasks::new(
                isa,
                samples,
                self.skip_silence,
                (
                    &self.task_layers,
                    &self.task_taken,
                    &self.tasks_left_of_group,
                ),
                &mut self.layers,
                &mut self.groups,
                output,
            );
            if task_count > 1 {
                runner.run_layer_tasks(task_count, &|task| tasks.run(task));
            }
            for task in 0..task_count {
                tasks.run(task);
            }
        }

        self.computed = self
            .task_layers
            .iter()
            .filter(|&&k| self.layers[k].transformed_this_analysis)
            .count();
        let mut wrote = false;
        for (g, group) in self.groups.iter().enumerate() {
            if !group.adds_this_analysis {
                continue;
            }
            if g > 0 {
                if wrote {
                    accumulate(isa, &group.warped, output);
                } else {
                    output.copy_from_slice(&group.warped);
                }
            }
            wrote = true;
        }
        self.first_fresh = self.groups[0].adds_this_analysis;
        if !wrote {
            output.fill(0.0);
        }
    }
}

struct LayerTasks<'a> {
    isa: Isa,
    samples: &'a [f32],
    skip_silence: bool,
    task_layers: &'a [usize],
    task_taken: &'a [AtomicBool],
    tasks_left_of_group: &'a [AtomicUsize],
    layers: *mut Layer,
    groups: *mut LayerGroup,
    output: *mut f32,
    output_len: usize,
    _borrowed: PhantomData<(&'a mut [Layer], &'a mut [LayerGroup], &'a mut [f32])>,
}

// SAFETY: `LayerTasks::run` reaches a layer only from the one call that took its task, and a group
// with its layers (and, for the first group, the output) only from the one call that ended the
// group's tasks; `Layer` is `Send + Sync` and `LayerGroup` is `Send` (asserted above). So sharing
// `LayerTasks` between the runner's threads never gives two threads the same memory at once.
unsafe impl Sync for LayerTasks<'_> {}

impl<'a> LayerTasks<'a> {
    fn new(
        isa: Isa,
        samples: &'a [f32],
        skip_silence: bool,
        (task_layers, task_taken, tasks_left_of_group): (
            &'a [usize],
            &'a [AtomicBool],
            &'a [AtomicUsize],
        ),
        layers: &'a mut [Layer],
        groups: &'a mut [LayerGroup],
        output: &'a mut [f32],
    ) -> Self {
        Self {
            isa,
            samples,
            skip_silence,
            task_layers,
            task_taken,
            tasks_left_of_group,
            layers: layers.as_mut_ptr(),
            groups: groups.as_mut_ptr(),
            output: output.as_mut_ptr(),
            output_len: output.len(),
            _borrowed: PhantomData,
        }
    }

    fn run(&self, task: usize) {
        let (Some(&layer_index), Some(taken)) =
            (self.task_layers.get(task), self.task_taken.get(task))
        else {
            return;
        };
        if taken.swap(true, Ordering::Relaxed) {
            return;
        }
        // SAFETY: `layer_index` is one of the layers (`Layers::analyze` took it from their
        // enumeration), the tasks name distinct layers, and this call alone took this task, so no
        // other reference to this layer lives while this one does; the layers no task names are
        // reached only by their group's sum, after every task of the group has ended.
        let layer = unsafe { &mut *self.layers.add(layer_index) };
        layer.transform(self.isa, self.samples, self.skip_silence);
        let group_index = layer.group;
        if self.tasks_left_of_group[group_index].fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        // SAFETY: only this call saw the group's count reach 0, so it alone reaches the group.
        let group = unsafe { &mut *self.groups.add(group_index) };
        // SAFETY: the group's range is its own (groups do not overlap), so other groups' tasks
        // touch none of these layers, and every task of this group has ended: no reference that
        // writes them lives.
        let layers = unsafe {
            std::slice::from_raw_parts(self.layers.add(group.layers.start), group.layers.len())
        };
        let output: &mut [f32] = if group_index == 0 {
            // SAFETY: the output is the first group's alone during the tasks, and this call alone
            // sums the first group.
            unsafe { std::slice::from_raw_parts_mut(self.output, self.output_len) }
        } else {
            &mut []
        };
        group.sum_and_warp(self.isa, layers, output);
    }
}

kernel! {
    /// `sum[i] += add[i]` over the shorter of the two.
    fn accumulate(add: &[f32], sum: &mut [f32]) {
        for (s, &a) in sum.iter_mut().zip(add) {
            *s += a;
        }
    }
}
