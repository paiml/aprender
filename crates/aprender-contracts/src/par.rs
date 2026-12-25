//! An ordered parallel map over a slice, on scoped threads.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Below this many items the work is done on the calling thread.
const MIN_ITEMS: usize = 32;
const MAX_THREADS: usize = 8;
/// A main thread's usual stack, so that a recursive `f` gets no less on a worker.
const STACK_BYTES: usize = 8 << 20;

/// `items.iter().map(f).collect()`, with `f` run on several threads.
///
/// Results come back in the order of `items`, whatever order they finish in. The
/// calling thread works too, so a thread that cannot be started costs speed and
/// nothing else. A panic in `f` panics here.
pub(crate) fn map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(MAX_THREADS));
    if items.len() < MIN_ITEMS || threads == 1 {
        return items.iter().map(f).collect();
    }
    map_on(threads, items, f)
}

/// The results of `jobs`, in their order, with several run at once. For few and long jobs.
pub(crate) fn run_all<R: Send>(jobs: &[Box<dyn Fn() -> R + Sync + '_>]) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(MAX_THREADS));
    map_on(threads, jobs, |job| job())
}

fn map_on<T: Sync, R: Send>(threads: usize, items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, R)>> = Mutex::new(Vec::with_capacity(items.len()));
    // Items are handed out one at a time: their sizes differ by orders of magnitude.
    let work = || {
        let mut mine = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = items.get(i) else { break };
            mine.push((i, f(item)));
        }
        done.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .append(&mut mine);
    };
    std::thread::scope(|s| {
        for _ in 1..threads {
            let worker = std::thread::Builder::new().stack_size(STACK_BYTES);
            if worker.spawn_scoped(s, work).is_err() {
                break;
            }
        }
        work();
    });
    let mut done = done
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    done.sort_unstable_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, r)| r).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_keeps_the_order_of_the_items() {
        for len in [0usize, 1, 2, 31, 32, 33, 1000] {
            let items: Vec<usize> = (0..len).collect();
            // Early items take longest, so they finish out of order.
            let f = |i: &usize| {
                if i % 7 == 0 {
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                i * 3
            };
            let want: Vec<usize> = items.iter().map(|i| i * 3).collect();
            assert_eq!(map(&items, f), want, "len {len}");
            for threads in [1, 2, 5] {
                assert_eq!(map_on(threads, &items, f), want, "len {len} on {threads}");
            }
        }
    }

    #[test]
    fn run_all_keeps_the_order_of_the_jobs() {
        for len in [0usize, 1, 2, 20] {
            let jobs: Vec<Box<dyn Fn() -> usize + Sync>> = (0..len)
                .map(|i| {
                    Box::new(move || {
                        std::thread::sleep(std::time::Duration::from_micros(
                            300 * (len - i) as u64,
                        ));
                        i
                    }) as Box<dyn Fn() -> usize + Sync>
                })
                .collect();
            assert_eq!(run_all(&jobs), (0..len).collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_panic_in_f_reaches_the_caller() {
        let items: Vec<usize> = (0..100).collect();
        let run = std::panic::AssertUnwindSafe(|| {
            map_on(4, &items, |i| {
                assert!(*i != 57, "item 57");
                *i
            })
        });
        assert!(std::panic::catch_unwind(run).is_err());
    }
}
