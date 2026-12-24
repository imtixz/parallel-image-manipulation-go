package main

import "math"

// Stretch options.
type StretchOpts struct {
	ClipLow, ClipHigh float64 // percentiles of brightness mapped to black and white
	Strength          float64 // asinh strength: larger lifts faint pixels more
}

var DefaultStretch = StretchOpts{ClipLow: 0.5, ClipHigh: 99.5, Strength: 30}

// Stretch makes faint detail visible.
//
//  1. histogram (parallel): each goroutine counts how many of its pixels have
//     each brightness 0..255.
//  2. curve (one core, tiny): add the histograms, find the brightness below
//     which ClipLow% of pixels fall and the one below which ClipHigh% fall,
//     and build a 256-entry table: old value -> new value.
//  3. remap (parallel): every pixel is replaced by its table entry.
//
// Pattern: map-reduce. Step 1 is the map, adding the histograms is the reduce.
func Stretch(in *Image, s Sched, o StretchOpts) Result {
	t := newTimer()
	out := NewImage(in.W, in.H)

	owner := make([]int32, in.H)
	hists := make([][256]int, max(s.N, 1))
	t.phase("histogram", true, func() {
		s.run(in.H, nil, func(worker, y0, y1 int) {
			h := &hists[worker]
			for i := y0 * in.W * 3; i < y1*in.W*3; i += 3 {
				h[luma(in.Pix[i], in.Pix[i+1], in.Pix[i+2])]++
			}
		})
	})

	var table [256]uint8
	t.phase("curve", false, func() {
		var hist [256]int
		for _, h := range hists {
			for v, c := range h {
				hist[v] += c
			}
		}
		lo := percentile(&hist, in.W*in.H, o.ClipLow)
		hi := percentile(&hist, in.W*in.H, o.ClipHigh)
		if hi <= lo {
			hi = lo + 1
		}
		for v := range table {
			x := float64(v-lo) / float64(hi-lo)
			x = math.Min(math.Max(x, 0), 1)
			table[v] = uint8(math.Asinh(o.Strength*x)/math.Asinh(o.Strength)*255 + 0.5)
		}
	})

	t.phase("remap", true, func() {
		s.run(in.H, owner, func(_, y0, y1 int) {
			for i := y0 * in.W * 3; i < y1*in.W*3; i++ {
				out.Pix[i] = table[in.Pix[i]]
			}
		})
	})
	return t.result(out, owner, "")
}

// percentile returns the brightness below which p percent of the pixels fall.
func percentile(hist *[256]int, pixels int, p float64) int {
	target := int(float64(pixels) * p / 100)
	seen := 0
	for v, c := range hist {
		seen += c
		if seen > target {
			return v
		}
	}
	return 255
}
