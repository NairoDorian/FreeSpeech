//! The instruction set the spectrum's hot kernels run with, detected once when a plan is made.
//!
//! Each kernel is written once and compiled twice: for the build's portable baseline, and on
//! `x86_64` with AVX2 and FMA enabled. The variant is chosen once at plan time, never per sample.

/// Private tag behind [`Isa`] so safe callers cannot forge an AVX2+FMA token without
/// runtime CPU feature detection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IsaKind {
    Baseline,
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
}

/// The kernel variant a plan binds to.
///
/// The type is sealed so an AVX2+FMA token can only be produced by [`Isa::detect`] after the CPU
/// has reported both features at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Isa(IsaKind);

impl Isa {
    /// The build's portable baseline (`x86-64-v2` on `x86_64`, NEON on `aarch64`).
    pub const BASELINE: Self = Self(IsaKind::Baseline);

    /// Returns the portable baseline variant.
    #[must_use]
    pub const fn baseline() -> Self {
        Self::BASELINE
    }

    /// The best variant this CPU runs.
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return Self(IsaKind::Avx2Fma);
        }
        Self::BASELINE
    }

    /// Whether this token authorizes AVX2 and FMA kernels.
    #[must_use]
    pub const fn is_avx2_fma(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            matches!(self.0, IsaKind::Avx2Fma)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = self;
            false
        }
    }

    /// A short name, for diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self.0 {
            IsaKind::Baseline => "baseline",
            #[cfg(target_arch = "x86_64")]
            IsaKind::Avx2Fma => "avx2+fma",
        }
    }
}

/// Defines `$name(isa, args...)` from one body, compiled for the baseline and, on `x86_64`, again
/// with AVX2 + FMA enabled, so the compiler vectorizes the same code for both.
macro_rules! kernel {
    ($(#[$meta:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block) => {
        $(#[$meta])*
        $vis fn $name(isa: $crate::spectrum::isa::Isa, $($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn body($($arg: $ty),*) $(-> $ret)? $body

            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            fn avx2($($arg: $ty),*) $(-> $ret)? {
                body($($arg),*)
            }

            #[cfg(target_arch = "x86_64")]
            if isa.is_avx2_fma() {
                // SAFETY: `Isa` is sealed; `is_avx2_fma()` is true only on a token returned by
                // `Isa::detect`, after the CPU reported both AVX2 and FMA.
                return unsafe { avx2($($arg),*) };
            }
            let _ = isa;
            body($($arg),*)
        }
    };
}
pub(crate) use kernel;

#[cfg(test)]
mod tests {
    use super::Isa;

    #[test]
    fn baseline_never_reports_avx2_and_detected_name_is_consistent() {
        assert!(!Isa::baseline().is_avx2_fma());
        assert_eq!(Isa::BASELINE.name(), "baseline");
        let detected = Isa::detect();
        if detected.is_avx2_fma() {
            assert_eq!(detected.name(), "avx2+fma");
        } else {
            assert_eq!(detected, Isa::BASELINE);
            assert_eq!(detected.name(), "baseline");
        }
    }
}
