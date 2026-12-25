package main

import "math"

// Sharpen options.
type SharpenOpts struct {
	Radius int     // how many pixels to each side the blur looks
	Amount float64 // how strongly the fine detail is added back
}

var DefaultSharpen = SharpenOpts{Radius: 3, Amount: 1.5}

// Sharpen makes fine detail crisper (astronomers call this an unsharp mask).
//
//  1. blur (parallel): make a blurred copy. Every pixel becomes a weighted
//     average of the pixels around it. It is done in two passes, first along
//     each row and then down each column, which gives the same result as
//     averaging the whole square but with far fewer sums.
//  2. sharpen (parallel): original - blurred is the fine detail that the blur
//     removed. Add that detail back onto the original, Amount times over.
//
// Pattern: neighbourhood (stencil). A pixel needs its neighbours, so a
// goroutine reads a few rows that belong to the strips above and below its
// own. That is safe because nobody writes to those arrays during the pass:
// each goroutine writes only the rows of its own strip.
func Sharpen(in *Image, s Sched, o SharpenOpts) Result {
	t := newTimer()
	w, h, r := in.W, in.H, o.Radius
	kernel := blurWeights(r)
	rowLen := w * 3
	blurred := make([]uint8, len(in.Pix)) // after the pass along the rows
	out := NewImage(w, h)
	owner := make([]int32, h)

	t.phase("blur", true, func() {
		s.run(h, nil, func(_, y0, y1 int) {
			for y := y0; y < y1; y++ {
				src := in.Pix[y*rowLen : (y+1)*rowLen]
				dst := blurred[y*rowLen : (y+1)*rowLen]
				for x := 0; x < w; x++ {
					var sum [3]int32
					for j, weight := range kernel {
						p := min(max(x+j-r, 0), w-1) * 3 // repeat the edge pixel past the border
						sum[0] += weight * int32(src[p])
						sum[1] += weight * int32(src[p+1])
						sum[2] += weight * int32(src[p+2])
					}
					dst[x*3] = uint8((sum[0] + weightHalf) >> weightBits)
					dst[x*3+1] = uint8((sum[1] + weightHalf) >> weightBits)
					dst[x*3+2] = uint8((sum[2] + weightHalf) >> weightBits)
				}
			}
		})
	})

	amount := int32(o.Amount*256 + 0.5)
	t.phase("sharpen", true, func() {
		s.run(h, owner, func(_, y0, y1 int) {
			rows := make([][]uint8, len(kernel))
			for y := y0; y < y1; y++ {
				// The rows above and below, some of them in a neighbouring strip.
				for j := range rows {
					yy := min(max(y+j-r, 0), h-1)
					rows[j] = blurred[yy*rowLen : (yy+1)*rowLen]
				}
				src := in.Pix[y*rowLen : (y+1)*rowLen]
				dst := out.Pix[y*rowLen : (y+1)*rowLen]
				for i := range dst {
					var sum int32
					for j, weight := range kernel {
						sum += weight * int32(rows[j][i])
					}
					blur := (sum + weightHalf) >> weightBits
					orig := int32(src[i])
					v := orig + (amount*(orig-blur))>>8
					dst[i] = uint8(min(max(v, 0), 255))
				}
			}
		})
	})
	return t.result(out, owner, "")
}

// The blur weights are whole numbers that add up to 1<<weightBits, so the
// result does not depend on floating-point rounding.
const (
	weightBits = 12
	weightHalf = 1 << (weightBits - 1)
)

// blurWeights returns 2r+1 bell-shaped weights: largest in the middle,
// falling off to the sides.
func blurWeights(r int) []int32 {
	sigma := float64(r) / 2
	raw := make([]float64, 2*r+1)
	total := 0.0
	for j := range raw {
		d := float64(j - r)
		raw[j] = math.Exp(-d * d / (2 * sigma * sigma))
		total += raw[j]
	}
	weights := make([]int32, len(raw))
	sum := int32(0)
	for j := range raw {
		weights[j] = int32(raw[j]/total*(1<<weightBits) + 0.5)
		sum += weights[j]
	}
	weights[r] += 1<<weightBits - sum // make them add up exactly
	return weights
}
