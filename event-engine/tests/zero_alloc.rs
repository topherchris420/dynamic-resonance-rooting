//! After startup, handling events and answering requests must not allocate.
//!
//! One test per file: the counter sees every allocation on its thread.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use event_plan::replay::{synthetic, Synthetic};
use event_plan::session::{Session, WINDOW};

thread_local! {
    static CALLS: Cell<u64> = const { Cell::new(0) };
}
struct Counting;
// SAFETY: every call is passed unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|c| c.set(c.get() + 1));
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        CALLS.with(|c| c.set(c.get() + 1));
        System.dealloc(at, layout)
    }
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        CALLS.with(|c| c.set(c.get() + 1));
        System.realloc(at, layout, size)
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn all_allocation_happens_at_startup() {
    // Long enough to wrap every buffer and rebuild every running sum many times.
    let records = synthetic(Synthetic {
        samples: 5_000,
        ..Default::default()
    });
    let before = CALLS.get();
    let mut session = Session::new(WINDOW).unwrap();
    let startup = CALLS.get() - before;
    assert!(startup > 0, "the counter is not counting");

    let before = CALLS.get();
    let digest = session.replay(&records);
    let running = CALLS.get() - before;
    assert_eq!(
        running,
        0,
        "{running} allocator calls over {} records",
        records.len()
    );
    assert_ne!(digest, Default::default());
}
