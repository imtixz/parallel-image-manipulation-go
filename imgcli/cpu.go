package main

import "math"

// CPUOnly is not an image edit: it is the yardstick for the others.
//
// It does a fixed amount of pure arithmetic, shared out between goroutines
// exactly as the rows of an image are, and touches no image at all. Its
// speedup is therefore the most this machine can give at that moment. An edit
// that reaches the same speedup is limited by the hardware, not by its design.
func CPUOnly(s Sched) Result {
	const pieces, stepsPerPiece = 4000, 100_000
	t := newTimer()
	sums := make([]float64, pieces)
	t.phase("arithmetic", true, func() {
		s.run(pieces, nil, func(_, start, end int) {
			for p := start; p < end; p++ {
				x := 0.0
				for i := range stepsPerPiece {
					x += math.Sqrt(float64(i)) * math.Sin(float64(i))
				}
				sums[p] = x
			}
		})
	})
	return t.result(NewImage(1, 1), make([]int32, 1), "")
}
