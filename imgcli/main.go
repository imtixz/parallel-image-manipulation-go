package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"hash/crc32"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
)

const usage = `imgcli - parallel image edits

Usage:
  imgcli stretch [flags] <image>   Make faint detail visible (contrast stretch)
  imgcli sharpen [flags] <image>   Make fine detail crisper (unsharp mask)
  imgcli stars   [flags] <image>   Find and count the stars
  imgcli bench   [flags] <image>   Time one edit at several goroutine counts
  imgcli pixels  <image>           Print how many pixels the image has

Flags for stretch, sharpen and stars:
  -n N        number of goroutines (default 1 = sequential)
  -chunk R    share the rows out as a queue of R-row pieces
              (default 0 = one equal strip per goroutine)
  -o FILE     where to write the result (.png or .jpg)
  -tint       colour the output by which goroutine produced it

Flags for bench:
  -edit NAME  stretch, sharpen or stars; or cpu, which does pure arithmetic
              on no image, split the same way, as a reference.
              Several can be given, separated by commas.
              Each run also reports what this process alone used: CPU time,
              average cores busy, memory asked for, and peak memory.
  -n LIST     goroutine counts to try, e.g. 1,2,4,8,10
  -reps R     runs per count (default 5)
  -chunk R    as above
  -csv FILE   append the timings to this CSV file
`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	var err error
	switch cmd, args := os.Args[1], os.Args[2:]; cmd {
	case "help", "-h", "--help":
		fmt.Print(usage)
	case "pixels":
		err = runPixels(args)
	case "stretch", "sharpen", "stars":
		err = runEdit(cmd, args)
	case "bench":
		err = runBench(args)
	default:
		fmt.Fprintf(os.Stderr, "imgcli: unknown command %q\n\n%s", cmd, usage)
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "imgcli:", err)
		os.Exit(1)
	}
}

// apply runs one edit with n goroutines.
func apply(edit string, in *Image, s Sched) (Result, error) {
	switch edit {
	case "stretch":
		return Stretch(in, s, DefaultStretch), nil
	case "sharpen":
		return Sharpen(in, s, DefaultSharpen), nil
	case "stars":
		return Stars(in, s, DefaultStars), nil
	case "cpu":
		return CPUOnly(s), nil
	}
	return Result{}, fmt.Errorf("unknown edit %q (want stretch, sharpen, stars or cpu)", edit)
}

func runEdit(edit string, args []string) error {
	fs := flag.NewFlagSet(edit, flag.ExitOnError)
	n := fs.Int("n", 1, "number of goroutines")
	chunk := fs.Int("chunk", 0, "rows per piece; 0 = one equal strip per goroutine")
	out := fs.String("o", "", "output file")
	tint := fs.Bool("tint", false, "colour the output by goroutine")
	fs.Parse(args)
	if fs.NArg() != 1 {
		return fmt.Errorf("usage: imgcli %s [flags] <image>", edit)
	}
	path := fs.Arg(0)

	in, err := Load(path)
	if err != nil {
		return err
	}
	res, err := apply(edit, in, Sched{N: *n, Chunk: *chunk})
	if err != nil {
		return err
	}
	fmt.Printf("%s  %d x %d px  %d goroutine(s)\n", edit, in.W, in.H, *n)
	for _, p := range res.Phases {
		kind := "parallel"
		if !p.Parallel {
			kind = "one core"
		}
		fmt.Printf("  %-10s %9.2f ms  (%s)\n", p.Name, p.Seconds*1000, kind)
	}
	fmt.Printf("  %-10s %9.2f ms\n", "total", res.Total*1000)
	if res.Note != "" {
		fmt.Println(" ", res.Note)
	}

	if *tint {
		res.Out.Tint(res.Owner)
	}
	if *out == "" {
		base := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
		*out = fmt.Sprintf("%s_%s.png", base, edit)
	}
	if err := res.Out.Save(*out); err != nil {
		return err
	}
	fmt.Println("  wrote", *out)
	return nil
}

// procUsage is what this process alone has consumed so far, as counted by the
// operating system and the Go runtime. Other programs are not included.
type procUsage struct {
	cpuUser, cpuSys float64 // seconds of CPU time, added up over all cores
	allocBytes      uint64  // bytes of memory the program has asked for in total
	preempted       int64   // times the OS took a core away from this process
	peakRSS         int64   // most memory the process has held at once, in bytes
}

func readUsage() procUsage {
	var ru syscall.Rusage
	syscall.Getrusage(syscall.RUSAGE_SELF, &ru)
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	seconds := func(t syscall.Timeval) float64 { return float64(t.Sec) + float64(t.Usec)/1e6 }
	return procUsage{seconds(ru.Utime), seconds(ru.Stime), ms.TotalAlloc, int64(ru.Nivcsw), int64(ru.Maxrss)}
}

// runBench times edits at several goroutine counts and checks that every
// count gives exactly the same output as the first one. Besides the time on
// the clock it records what this process used: CPU time, memory, and how
// often the operating system interrupted it.
func runBench(args []string) error {
	fs := flag.NewFlagSet("bench", flag.ExitOnError)
	editList := fs.String("edit", "", "stretch, sharpen, stars or cpu; several separated by commas")
	list := fs.String("n", "1,2,4,8", "goroutine counts")
	reps := fs.Int("reps", 5, "runs per count")
	chunk := fs.Int("chunk", 0, "rows per piece; 0 = one equal strip per goroutine")
	csvPath := fs.String("csv", "", "append timings to this CSV file")
	fs.Parse(args)
	if fs.NArg() != 1 || *editList == "" {
		return fmt.Errorf("usage: imgcli bench -edit NAME[,NAME] [flags] <image>")
	}
	var counts []int
	for s := range strings.SplitSeq(*list, ",") {
		v, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil || v < 1 {
			return fmt.Errorf("bad goroutine count %q", s)
		}
		counts = append(counts, v)
	}
	path := fs.Arg(0)
	in, err := Load(path)
	if err != nil {
		return err
	}

	var records [][]string
	sched := "strips"
	if *chunk > 0 {
		sched = "queue"
	}
	const mb = 1 << 20
	for edit := range strings.SplitSeq(*editList, ",") {
		workPixels := in.W * in.H
		if edit == "cpu" {
			workPixels = 0
		}
		fmt.Printf("%s on %s: %d x %d px, %d cores, %s, best of %d runs\n", edit, filepath.Base(path), in.W, in.H, runtime.NumCPU(), sched, *reps)
		fmt.Printf("%4s %10s %8s %10s %7s %9s   %s\n", "n", "clock ms", "speedup", "cpu ms", "cores", "alloc MB", "phases (ms)")
		var want uint32
		var wantNote string
		var base float64
		for ci, n := range counts {
			best := Result{Total: 1e18}
			var bestUse procUsage
			for r := 0; r < *reps; r++ {
				runtime.GC()
				before := readUsage()
				res, err := apply(edit, in, Sched{N: n, Chunk: *chunk})
				after := readUsage()
				if err != nil {
					return err
				}
				use := procUsage{after.cpuUser - before.cpuUser, after.cpuSys - before.cpuSys,
					after.allocBytes - before.allocBytes, after.preempted - before.preempted, after.peakRSS}
				if r == 0 {
					sum := crc32.ChecksumIEEE(res.Out.Pix)
					if ci == 0 {
						want, wantNote = sum, res.Note
					} else if sum != want || res.Note != wantNote {
						return fmt.Errorf("%s with %d goroutines gave a different result from %d (%s vs %s)", edit, n, counts[0], res.Note, wantNote)
					}
				}
				for _, p := range append(res.Phases, Phase{"total", true, res.Total}) {
					rec := []string{edit, filepath.Base(path), strconv.Itoa(in.W), strconv.Itoa(in.H),
						strconv.Itoa(workPixels), sched, strconv.Itoa(n), strconv.Itoa(r), p.Name, strconv.FormatBool(p.Parallel),
						strconv.FormatFloat(p.Seconds, 'f', 6, 64), "", "", "", "", ""}
					if p.Name == "total" { // the process figures cover the whole run
						rec[11] = strconv.FormatFloat(use.cpuUser, 'f', 6, 64)
						rec[12] = strconv.FormatFloat(use.cpuSys, 'f', 6, 64)
						rec[13] = strconv.FormatFloat(float64(use.allocBytes)/mb, 'f', 2, 64)
						rec[14] = strconv.FormatInt(use.preempted, 10)
						rec[15] = strconv.FormatFloat(float64(use.peakRSS)/mb, 'f', 1, 64)
					}
					records = append(records, rec)
				}
				if res.Total < best.Total {
					best, bestUse = res, use
				}
				res.Out = nil
			}
			if ci == 0 {
				base = best.Total
			}
			var parts []string
			for _, p := range best.Phases {
				parts = append(parts, fmt.Sprintf("%s %.1f", p.Name, p.Seconds*1000))
			}
			cpu := bestUse.cpuUser + bestUse.cpuSys
			fmt.Printf("%4d %10.1f %7.2fx %10.1f %7.2f %9.1f   %s\n", n, best.Total*1000, base/best.Total, cpu*1000, cpu/best.Total,
				float64(bestUse.allocBytes)/mb, strings.Join(parts, ", "))
		}
		if wantNote != "" {
			fmt.Println("result:", wantNote, "(identical at every goroutine count)")
		} else {
			fmt.Println("output identical at every goroutine count")
		}
	}
	fmt.Printf("peak memory of this process: %.0f MB\n", float64(readUsage().peakRSS)/mb)

	if *csvPath == "" {
		return nil
	}
	_, statErr := os.Stat(*csvPath)
	f, err := os.OpenFile(*csvPath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	w := csv.NewWriter(f)
	if statErr != nil {
		w.Write([]string{"edit", "image", "width", "height", "work_pixels", "sched", "goroutines", "rep", "phase", "parallel", "seconds",
			"cpu_user_s", "cpu_sys_s", "alloc_mb", "preempted", "peak_rss_mb"})
	}
	w.WriteAll(records)
	if err := w.Error(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// runPixels reads only the image header, so it does not decode the pixels.
func runPixels(args []string) error {
	if len(args) != 1 {
		return fmt.Errorf("usage: imgcli pixels <image>")
	}
	f, err := os.Open(args[0])
	if err != nil {
		return err
	}
	defer f.Close()

	cfg, format, err := image.DecodeConfig(f)
	if err != nil {
		return fmt.Errorf("%s: %w", args[0], err)
	}
	fmt.Printf("%s: %d x %d = %d pixels (%s)\n", args[0], cfg.Width, cfg.Height, cfg.Width*cfg.Height, format)
	return nil
}
