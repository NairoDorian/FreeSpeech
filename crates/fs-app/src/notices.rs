//! Notices: failures that must stay visible until resolved or dismissed.
//!
//! Each [`NoticeSource`] holds one notice, the newest, so a source cannot pile
//! up a history. [`NoticeManager::raise`] is how a failure is reported and
//! [`NoticeManager::clear`] is called when the source next succeeds.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};

use fs_core::{Notice, NoticeSeverity, NoticeSource};

/// What listeners receive after every change.
#[derive(Clone, Debug)]
pub struct NoticeUpdate {
    /// Grows by one per change. A listener that receives updates out of order
    /// (they are delivered outside the lock) keeps the highest.
    pub revision: u64,
    /// Every active notice, newest first.
    pub notices: Vec<Notice>,
    /// The notice just raised; `None` when one was removed.
    pub raised: Option<Notice>,
}

type Listener = Arc<dyn Fn(&NoticeUpdate) + Send + Sync>;

#[derive(Default)]
struct State {
    active: Vec<Notice>,
    revision: u64,
}

impl State {
    fn update(&mut self, raised: Option<Notice>) -> NoticeUpdate {
        self.revision += 1;
        NoticeUpdate {
            revision: self.revision,
            notices: self.active.clone(),
            raised,
        }
    }
}

/// The active notices and who is told about them.
#[derive(Default)]
pub struct NoticeManager {
    state: Mutex<State>,
    listeners: Mutex<Vec<Listener>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The same failure again, whenever it happened.
fn same_notice(a: &Notice, b: &Notice) -> bool {
    a.source == b.source
        && a.code == b.code
        && a.severity == b.severity
        && a.message == b.message
        && a.remedy == b.remedy
}

impl NoticeManager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Calls `listener` after every change, on the thread that made it, with no
    /// lock held.
    pub fn subscribe(&self, listener: impl Fn(&NoticeUpdate) + Send + Sync + 'static) {
        lock(&self.listeners).push(Arc::new(listener));
    }

    /// The same updates as a channel.
    pub fn channel(&self) -> mpsc::Receiver<NoticeUpdate> {
        let (tx, rx) = mpsc::channel();
        self.subscribe(move |update| {
            let _ = tx.send(update.clone());
        });
        rx
    }

    /// Replaces the source's notice. Returns `false` when the newest notice is
    /// already this one, so a repeated failure does not pop up twice.
    pub fn raise(&self, notice: Notice) -> bool {
        let update = {
            let mut state = lock(&self.state);
            if state
                .active
                .first()
                .is_some_and(|first| same_notice(first, &notice))
            {
                return false;
            }
            state.active.retain(|n| n.source != notice.source);
            state.active.insert(0, notice.clone());
            state.update(Some(notice))
        };
        self.publish(&update);
        true
    }

    /// Removes the source's notice. Returns whether there was one.
    pub fn clear(&self, source: NoticeSource) -> bool {
        self.clear_matching(source, None)
    }

    /// Removes the source's notice, but only if it has `code` when one is given.
    pub fn clear_matching(&self, source: NoticeSource, code: Option<&str>) -> bool {
        let update = {
            let mut state = lock(&self.state);
            let before = state.active.len();
            state
                .active
                .retain(|n| n.source != source || code.is_some_and(|c| n.code.as_str() != c));
            if state.active.len() == before {
                return false;
            }
            state.update(None)
        };
        self.publish(&update);
        true
    }

    /// The user is done with a notice. Matching the code as well as the source
    /// leaves alone a newer notice that replaced it after the view was drawn.
    pub fn dismiss(&self, source: NoticeSource, code: &str) -> bool {
        self.clear_matching(source, Some(code))
    }

    /// Every active notice, newest first.
    #[must_use]
    pub fn active(&self) -> Vec<Notice> {
        lock(&self.state).active.clone()
    }

    /// The notice a tray names: the newest error, else the newest of any kind.
    #[must_use]
    pub fn headline(&self) -> Option<Notice> {
        let state = lock(&self.state);
        state
            .active
            .iter()
            .find(|n| n.severity == NoticeSeverity::Error)
            .or_else(|| state.active.first())
            .cloned()
    }

    fn publish(&self, update: &NoticeUpdate) {
        let listeners = lock(&self.listeners).clone();
        for listener in listeners {
            listener(update);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn notice(source: NoticeSource, code: &'static str, severity: NoticeSeverity) -> Notice {
        Notice::new(source, code, severity, code)
    }

    fn codes(manager: &NoticeManager) -> Vec<String> {
        manager
            .active()
            .iter()
            .map(|n| n.code.as_str().to_owned())
            .collect()
    }

    #[test]
    fn one_slot_per_source_newest_first() {
        let m = NoticeManager::new();
        m.raise(notice(NoticeSource::Audio, "a.1", NoticeSeverity::Error));
        m.raise(notice(NoticeSource::Engine, "e.1", NoticeSeverity::Warning));
        m.raise(notice(NoticeSource::Audio, "a.2", NoticeSeverity::Warning));
        assert_eq!(codes(&m), ["a.2", "e.1"]);
        assert!(
            !m.raise(notice(NoticeSource::Audio, "a.2", NoticeSeverity::Warning)),
            "the same failure again changes nothing"
        );
    }

    #[test]
    fn dismiss_needs_both_source_and_code() {
        let m = NoticeManager::new();
        m.raise(notice(NoticeSource::Audio, "a.1", NoticeSeverity::Error));
        assert!(!m.dismiss(NoticeSource::Audio, "a.0"));
        assert!(!m.dismiss(NoticeSource::Engine, "a.1"));
        assert_eq!(codes(&m), ["a.1"]);
        assert!(m.dismiss(NoticeSource::Audio, "a.1"));
        assert!(m.active().is_empty());
        assert!(!m.clear(NoticeSource::Audio));
    }

    #[test]
    fn headline_prefers_an_error() {
        let m = NoticeManager::new();
        assert!(m.headline().is_none());
        m.raise(notice(NoticeSource::Audio, "a.1", NoticeSeverity::Error));
        m.raise(notice(NoticeSource::Engine, "e.1", NoticeSeverity::Warning));
        assert_eq!(m.headline().unwrap().code.as_str(), "a.1");
    }

    #[test]
    fn listeners_see_every_change_and_may_read_back() {
        let m = Arc::new(NoticeManager::new());
        let rx = m.channel();
        let reader = Arc::clone(&m);
        m.subscribe(move |_| {
            let _ = reader.active();
        });
        m.raise(notice(NoticeSource::App, "x", NoticeSeverity::Info));
        m.clear(NoticeSource::App);
        let first = rx.try_recv().unwrap();
        let second = rx.try_recv().unwrap();
        assert!(first.raised.is_some() && second.raised.is_none());
        assert!(second.revision > first.revision);
        assert!(second.notices.is_empty());
        assert!(rx.try_recv().is_err());
    }
}
