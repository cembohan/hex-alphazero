//! A fixed group of threads that work through lists together.
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Every thread that takes part calls this once. It lives on the stack of `run`, which doesn't return before
/// the last thread is out, so the pointer never outlives it.
#[derive(Clone, Copy)]
struct Job(*const (dyn Fn() + Sync));
unsafe impl Send for Job {}

#[derive(Default)]
struct State {
    /// What to do now. Gone as soon as the work has run out, so a thread that wakes up late just sleeps on.
    job: Option<Job>,
    /// Goes up with every job, so that no thread takes the same one twice.
    number: u64,
    /// Threads busy with the current job, without the caller.
    inside: usize,
    panicked: bool,
    closing: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    start: Condvar,
    out: Condvar,
}

pub struct Pool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    /// Held during a job: if several callers share the pool, they take turns.
    turn: Mutex<()>,
}

impl Pool {
    /// `threads` counts the caller, who works too. The others start now and sleep between jobs.
    pub fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared::default());
        let threads = (1..threads)
            .map(|_| {
                let shared = shared.clone();
                std::thread::spawn(move || shared.serve())
            })
            .collect();
        Pool { shared, threads, turn: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    /// Call `work(i, &mut items[i])` for every item, spread over the threads in no fixed order.
    pub fn for_each<T: Send>(&self, items: &mut [T], work: impl Fn(usize, &mut T) + Sync) {
        struct Items<T>(*mut T);
        unsafe impl<T: Send> Sync for Items<T> {}
        impl<T> Items<T> {
            /// Safety: `i` must be in range, and each one may be asked for only once.
            #[allow(clippy::mut_from_ref)]
            unsafe fn get(&self, i: usize) -> &mut T {
                &mut *self.0.add(i)
            }
        }
        let (count, next, items) = (items.len(), AtomicUsize::new(0), Items(items.as_mut_ptr()));
        // Several at a time, so that the counter is no bottleneck, but few enough to even out slow ones.
        let portion = (count / (8 * self.threads())).max(1);
        self.run(&|| loop {
            let first = next.fetch_add(portion, Relaxed);
            if first >= count {
                return;
            }
            for i in first..(first + portion).min(count) {
                // Safety: the counter gives every index to exactly one thread.
                work(i, unsafe { items.get(i) });
            }
        });
    }

    fn run(&self, work: &(dyn Fn() + Sync)) {
        if self.threads.is_empty() {
            return work();
        }
        // A panic in earlier work leaves nothing broken in here, so a poisoned lock is still good.
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        // Safety: only the lifetime changes, see `Job`.
        let job = Job(unsafe { std::mem::transmute::<*const (dyn Fn() + Sync), *const (dyn Fn() + Sync)>(work) });
        let mut state = self.shared.state.lock().unwrap();
        state.job = Some(job);
        state.number += 1;
        drop(state);
        self.shared.start.notify_all();
        let mine = catch_unwind(AssertUnwindSafe(work));
        let mut state = self.shared.state.lock().unwrap();
        state.job = None;
        while state.inside > 0 {
            state = self.shared.out.wait(state).unwrap();
        }
        let panicked = std::mem::take(&mut state.panicked);
        drop(state);
        if let Err(panic) = mine {
            resume_unwind(panic);
        }
        assert!(!panicked, "a worker thread panicked");
    }
}

impl Shared {
    fn serve(&self) {
        let (mut state, mut seen) = (self.state.lock().unwrap(), 0);
        while !state.closing {
            match state.job {
                Some(Job(work)) if state.number != seen => {
                    seen = state.number;
                    state.inside += 1;
                    drop(state);
                    // Safety: `run` waits until `inside` is 0 again. Workers never hold the lock while they work.
                    let result = catch_unwind(AssertUnwindSafe(|| unsafe { (*work)() }));
                    state = self.state.lock().unwrap();
                    state.panicked |= result.is_err();
                    state.inside -= 1;
                    if state.inside == 0 {
                        self.out.notify_one();
                    }
                }
                _ => state = self.start.wait(state).unwrap(),
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().closing = true;
        self.shared.start.notify_all();
        self.threads.drain(..).for_each(|t| drop(t.join()));
    }
}
