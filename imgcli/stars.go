package main

import (
	"fmt"
	"math"
)

// Stars options.
type StarsOpts struct {
	Tile        int     // the image is judged in Tile x Tile px squares
	K           float64 // a star pixel is K standard deviations above its square's average
	MinContrast float64 // and at least this much brighter (0..255), so flat sky gives nothing
}

var DefaultStars = StarsOpts{Tile: 64, K: 1.5, MinContrast: 12}

// Stars finds and counts the stars in an image.
//
//  1. threshold (parallel): the image is divided into squares. In each square,
//     a pixel is marked as "star" if it is clearly brighter than that square's
//     average.
//  2. label (parallel): each goroutine takes one strip and groups its star
//     pixels into blobs: pixels that touch belong to the same blob.
//  3. stitch (one core): a blob lying across the border between two strips was
//     seen as two blobs. Walk along every border and join them. Then count.
//
// Pattern: parallel work followed by a serial merge. Step 3 cannot be shared
// out, because joining two blobs can change which blobs their neighbours
// belong to.
//
// The output image is white where a star pixel was found.
func Stars(in *Image, s Sched, o StarsOpts) Result {
	t := newTimer()
	w, h := in.W, in.H
	mask := make([]uint8, w*h)   // 1 = star pixel
	labels := make([]int32, w*h) // blob number of each star pixel, within its strip

	t.phase("threshold", true, func() {
		tileRows := (h + o.Tile - 1) / o.Tile
		tiles := Sched{N: s.N, Chunk: (s.Chunk + o.Tile - 1) / o.Tile}
		tiles.run(tileRows, nil, func(_, t0, t1 int) {
			for ty := t0; ty < t1; ty++ {
				for tx := 0; tx*o.Tile < w; tx++ {
					thresholdTile(in, mask, tx*o.Tile, ty*o.Tile, o)
				}
			}
		})
	})

	// Every strip keeps its own table of blobs. parents[s][b] says which blob
	// b has been joined to (or b itself if it stands alone).
	//
	// The strips are the N equal strips, or with a queue the pieces of Chunk
	// rows. A sequential run has one strip: the whole image, nothing to stitch.
	strips := 1
	if s.N > 1 && s.Chunk > 0 {
		strips = (h + s.Chunk - 1) / s.Chunk
	} else if s.N > 1 {
		strips = min(s.N, h)
	}
	starts := make([]int, strips+1)
	for i := range starts {
		starts[i] = i * h / strips
		if s.N > 1 && s.Chunk > 0 {
			starts[i] = min(i*s.Chunk, h)
		}
	}
	parents := make([][]int32, strips)
	owner := make([]int32, h)
	t.phase("label", true, func() {
		// Here the queue hands out whole strips, one at a time.
		parallelFor(strips, s.N, min(s.Chunk, 1), func(worker, s0, s1 int) {
			for i := s0; i < s1; i++ {
				parents[i] = labelStrip(mask, labels, w, starts[i], starts[i+1])
				for y := starts[i]; y < starts[i+1]; y++ {
					owner[y] = int32(worker)
				}
			}
		})
	})

	count := 0
	t.phase("stitch", false, func() {
		// Put all strips' blob tables into one table.
		offset := make([]int32, strips)
		total := 0
		for s, p := range parents {
			offset[s] = int32(total)
			total += len(p) - 1
		}
		all := make([]int32, total+1)
		for s, p := range parents {
			for b := 1; b < len(p); b++ {
				all[offset[s]+int32(b)] = offset[s] + p[b]
			}
		}
		// Join blobs that touch across a border.
		for s := 1; s < strips; s++ {
			below, above := starts[s]*w, (starts[s]-1)*w
			for x := 0; x < w; x++ {
				if mask[below+x] == 0 {
					continue
				}
				for nx := max(x-1, 0); nx <= min(x+1, w-1); nx++ {
					if mask[above+nx] != 0 {
						join(all, offset[s]+labels[below+x], offset[s-1]+labels[above+nx])
					}
				}
			}
		}
		// Each blob that was never joined to another is one star.
		for b := 1; b <= total; b++ {
			if all[b] == int32(b) {
				count++
			}
		}
	})

	out := NewImage(w, h)
	t.phase("draw", true, func() {
		s.run(h, nil, func(_, y0, y1 int) {
			for i := y0 * w; i < y1*w; i++ {
				if mask[i] != 0 {
					out.Pix[i*3], out.Pix[i*3+1], out.Pix[i*3+2] = 255, 255, 255
				}
			}
		})
	})
	return t.result(out, owner, fmt.Sprintf("%d stars", count))
}

// thresholdTile marks the star pixels of one square of the image.
func thresholdTile(in *Image, mask []uint8, x0, y0 int, o StarsOpts) {
	x1, y1 := min(x0+o.Tile, in.W), min(y0+o.Tile, in.H)
	var sum, sumSq float64
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			i := (y*in.W + x) * 3
			v := float64(luma(in.Pix[i], in.Pix[i+1], in.Pix[i+2]))
			sum += v
			sumSq += v * v
		}
	}
	count := float64((x1 - x0) * (y1 - y0))
	mean := sum / count
	spread := math.Sqrt(math.Max(sumSq/count-mean*mean, 0))
	limit := mean + math.Max(o.K*spread, o.MinContrast)
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			i := y*in.W + x
			if float64(luma(in.Pix[i*3], in.Pix[i*3+1], in.Pix[i*3+2])) > limit {
				mask[i] = 1
			}
		}
	}
}

// labelStrip groups the star pixels of rows y0..y1-1 into blobs and returns
// the strip's blob table. It never looks outside its own strip.
//
// It goes through the pixels in reading order. A star pixel takes the blob
// number of a neighbour already visited (left, or one of the three above). If
// two of those neighbours have different blobs, the blobs are joined. If none
// is a star pixel, a new blob starts.
func labelStrip(mask []uint8, labels []int32, w, y0, y1 int) []int32 {
	parent := []int32{0} // blob 0 is "not a star"
	for y := y0; y < y1; y++ {
		row := y * w
		for x := 0; x < w; x++ {
			if mask[row+x] == 0 {
				continue
			}
			var blob int32
			if x > 0 && mask[row+x-1] != 0 {
				blob = labels[row+x-1]
			}
			if y > y0 {
				up := row - w
				for nx := max(x-1, 0); nx <= min(x+1, w-1); nx++ {
					if mask[up+nx] == 0 {
						continue
					}
					if blob == 0 {
						blob = labels[up+nx]
					} else if labels[up+nx] != blob {
						blob = join(parent, blob, labels[up+nx])
					}
				}
			}
			if blob == 0 {
				blob = int32(len(parent))
				parent = append(parent, blob)
			}
			labels[row+x] = blob
		}
	}
	return parent
}

// find follows the table from blob b to the blob it ultimately belongs to.
func find(parent []int32, b int32) int32 {
	for parent[b] != b {
		parent[b] = parent[parent[b]] // shorten the chain as we go
		b = parent[b]
	}
	return b
}

// join records that blobs a and b are the same blob.
func join(parent []int32, a, b int32) int32 {
	a, b = find(parent, a), find(parent, b)
	if a < b {
		parent[b] = a
		return a
	}
	parent[a] = b
	return b
}
