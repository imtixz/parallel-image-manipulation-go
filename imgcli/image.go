package main

import (
	"bufio"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

// Image is a plain RGB picture: 3 bytes per pixel, row after row.
// Pixel (x, y) starts at Pix[(y*W+x)*3].
type Image struct {
	W, H int
	Pix  []uint8
}

func NewImage(w, h int) *Image {
	return &Image{W: w, H: h, Pix: make([]uint8, w*h*3)}
}

// luma is the brightness of an RGB pixel, 0 to 255.
func luma(r, g, b uint8) uint8 {
	return uint8((77*int(r) + 150*int(g) + 29*int(b)) >> 8)
}

// Load decodes a JPEG, PNG or GIF file into an Image.
// Decoding is done by the standard library on one core; it is never timed as
// part of an edit.
func Load(path string) (*Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	src, _, err := image.Decode(bufio.NewReaderSize(f, 1<<20))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return toRGB(src), nil
}

// toRGB copies any decoded image into our flat RGB layout, using every core.
func toRGB(src image.Image) *Image {
	b := src.Bounds()
	out := NewImage(b.Dx(), b.Dy())
	w := out.W
	parallelFor(out.H, runtime.NumCPU(), 0, func(_, y0, y1 int) {
		for y := y0; y < y1; y++ {
			dst := out.Pix[y*w*3 : (y+1)*w*3]
			sy := b.Min.Y + y
			switch s := src.(type) {
			case *image.YCbCr:
				for x := 0; x < w; x++ {
					yi := s.YOffset(b.Min.X+x, sy)
					ci := s.COffset(b.Min.X+x, sy)
					dst[x*3], dst[x*3+1], dst[x*3+2] = color.YCbCrToRGB(s.Y[yi], s.Cb[ci], s.Cr[ci])
				}
			case *image.RGBA:
				row := s.Pix[s.PixOffset(b.Min.X, sy):]
				for x := 0; x < w; x++ {
					copy(dst[x*3:x*3+3], row[x*4:x*4+3])
				}
			case *image.NRGBA:
				row := s.Pix[s.PixOffset(b.Min.X, sy):]
				for x := 0; x < w; x++ {
					copy(dst[x*3:x*3+3], row[x*4:x*4+3])
				}
			case *image.Gray:
				row := s.Pix[s.PixOffset(b.Min.X, sy):]
				for x := 0; x < w; x++ {
					dst[x*3], dst[x*3+1], dst[x*3+2] = row[x], row[x], row[x]
				}
			default:
				for x := 0; x < w; x++ {
					r, g, bl, _ := src.At(b.Min.X+x, sy).RGBA()
					dst[x*3], dst[x*3+1], dst[x*3+2] = uint8(r>>8), uint8(g>>8), uint8(bl>>8)
				}
			}
		}
	})
	return out
}

// Save writes the image as PNG, or as JPEG if the path ends in .jpg or .jpeg.
func (im *Image) Save(path string) error {
	rgba := image.NewNRGBA(image.Rect(0, 0, im.W, im.H))
	parallelFor(im.H, runtime.NumCPU(), 0, func(_, y0, y1 int) {
		for i := y0 * im.W; i < y1*im.W; i++ {
			rgba.Pix[i*4], rgba.Pix[i*4+1], rgba.Pix[i*4+2], rgba.Pix[i*4+3] = im.Pix[i*3], im.Pix[i*3+1], im.Pix[i*3+2], 255
		}
	})
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriterSize(f, 1<<20)
	switch strings.ToLower(filepath.Ext(path)) {
	case ".jpg", ".jpeg":
		err = jpeg.Encode(w, rgba, &jpeg.Options{Quality: 92})
	default:
		err = (&png.Encoder{CompressionLevel: png.BestSpeed}).Encode(w, rgba)
	}
	if err == nil {
		err = w.Flush()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}

// stripColours are used by -tint, one colour per goroutine.
var stripColours = [][3]int{
	{255, 92, 92}, {255, 190, 60}, {120, 220, 110}, {80, 200, 230}, {120, 140, 255},
	{220, 120, 250}, {255, 140, 190}, {190, 220, 80}, {90, 230, 190}, {250, 160, 100},
}

// Tint colours every row by the goroutine that produced it.
func (im *Image) Tint(owner []int32) {
	parallelFor(im.H, runtime.NumCPU(), 0, func(_, y0, y1 int) {
		for y := y0; y < y1; y++ {
			c := stripColours[int(owner[y])%len(stripColours)]
			for i := y * im.W * 3; i < (y+1)*im.W*3; i += 3 {
				for k := range 3 {
					im.Pix[i+k] = uint8((int(im.Pix[i+k])*60 + c[k]*40) / 100)
				}
			}
		}
	})
}
