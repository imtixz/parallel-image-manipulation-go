package main

import (
	"sync"
	"sync/atomic"
	"time"
)

// Sched says how the rows of an image are shared out between goroutines.
//
// Chunk = 0, "strips": the rows are cut into N equal strips and each
// goroutine gets one. Simple, but if one strip is slower (more work in it, or
// a slower core under it) everyone waits for that one.
//
// Chunk > 0, "queue": the rows are cut into many small pieces of Chunk rows.
// Each goroutine keeps taking the next piece until none are left, so a fast
// core simply does more pieces.
type Sched struct {
	N     int // number of goroutines; 1 = sequential
	Chunk int // rows per piece, or 0 for one equal strip per goroutine
}

// run calls work for every part of the range 0..total, using s.N goroutines.
// worker is the goroutine's number; the part covers start..end-1.
// If owner is not nil, owner[row] is set to the goroutine that did that row.
//
// With N = 1 there are no goroutines at all: work runs directly. That is the
// sequential baseline every speedup is measured against.
func (s Sched) run(total int, owner []int32, work func(worker, start, end int)) {
	parallelFor(total, s.N, s.Chunk, func(worker, start, end int) {
		for i := start; i < end && owner != nil; i++ {
			owner[i] = int32(worker)
		}
		work(worker, start, end)
	})
}

func parallelFor(total, n, chunk int, work func(worker, start, end int)) {
	if n <= 1 || total <= 1 {
		work(0, 0, total)
		return
	}
	var wg sync.WaitGroup
	if chunk <= 0 { // strips
		n = min(n, total)
		for i := range n {
			wg.Go(func() { work(i, i*total/n, (i+1)*total/n) })
		}
		wg.Wait()
		return
	}
	var next atomic.Int64 // first row nobody has taken yet
	for i := range n {
		wg.Go(func() {
			for {
				start := int(next.Add(int64(chunk))) - chunk
				if start >= total {
					return
				}
				work(i, start, min(start+chunk, total))
			}
		})
	}
	wg.Wait()
}

// Phase is one timed step of an edit.
type Phase struct {
	Name     string
	Parallel bool // false = this step always runs on one core
	Seconds  float64
}

// Result is what every edit returns.
type Result struct {
	Out    *Image
	Owner  []int32 // which goroutine produced each row of Out
	Phases []Phase
	Total  float64 // whole edit, including memory allocation between phases
	Note   string  // extra output, e.g. the star count
}

// timer collects the phases of one run.
type timer struct {
	start  time.Time
	phases []Phase
}

func newTimer() *timer { return &timer{start: time.Now()} }

func (t *timer) phase(name string, parallel bool, f func()) {
	begin := time.Now()
	f()
	t.phases = append(t.phases, Phase{name, parallel, time.Since(begin).Seconds()})
}

func (t *timer) result(out *Image, owner []int32, note string) Result {
	return Result{Out: out, Owner: owner, Phases: t.phases, Total: time.Since(t.start).Seconds(), Note: note}
}
