package gocluster

import (
	"container/heap"
	"fmt"
	"math"
)

// OPTICSOptions configures OPTICS ordering and cluster extraction.
type OPTICSOptions struct {
	Eps      float64 // neighborhood radius; use +Inf to keep full ordering
	MinPts   int
	Distance DistanceFunc
	// ExtractEps cuts the reachability plot into clusters (xi-less extraction).
	// Zero means use Eps.
	ExtractEps float64
}

func (o *OPTICSOptions) normalize() error {
	if o.Eps < 0 {
		return fmt.Errorf("gocluster: Eps must be >= 0")
	}
	if o.Eps == 0 {
		o.Eps = math.Inf(1)
	}
	if o.MinPts <= 0 {
		o.MinPts = 3
	}
	if o.Distance == nil {
		o.Distance = Euclidean
	}
	if o.ExtractEps <= 0 {
		if math.IsInf(o.Eps, 1) {
			o.ExtractEps = 0.5
		} else {
			o.ExtractEps = o.Eps
		}
	}
	return nil
}

// OPTICS produces a density-based ordering and extracts clusters via ExtractEps.
type OPTICS struct {
	Opts OPTICSOptions
	// Order is filled after Fit: processing order of point indices.
	Order []int
	// Reachability[i] is the reachability distance of points[i]; Inf if undefined.
	Reachability []float64
	CoreDist     []float64
}

func (o *OPTICS) Fit(points []Point) (*Result, error) {
	opts := o.Opts
	if err := opts.normalize(); err != nil {
		return nil, err
	}
	if err := validatePoints(points); err != nil {
		return nil, err
	}
	n := len(points)
	processed := make([]bool, n)
	reach := make([]float64, n)
	core := make([]float64, n)
	for i := range reach {
		reach[i] = math.Inf(1)
		core[i] = math.Inf(1)
	}
	order := make([]int, 0, n)

	neighborsOf := func(i int) ([]int, []float64) {
		idx := make([]int, 0)
		ds := make([]float64, 0)
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			d := opts.Distance(points[i].V, points[j].V)
			if d <= opts.Eps {
				idx = append(idx, j)
				ds = append(ds, d)
			}
		}
		return idx, ds
	}

	coreDistance := func(ds []float64) float64 {
		if len(ds) < opts.MinPts {
			return math.Inf(1)
		}
		// MinPts-th nearest neighbor distance (1-based among neighbors excluding self).
		cp := append([]float64(nil), ds...)
		// partial sort
		for a := 0; a < opts.MinPts; a++ {
			min := a
			for b := a + 1; b < len(cp); b++ {
				if cp[b] < cp[min] {
					min = b
				}
			}
			cp[a], cp[min] = cp[min], cp[a]
		}
		return cp[opts.MinPts-1]
	}

	for i := 0; i < n; i++ {
		if processed[i] {
			continue
		}
		processed[i] = true
		order = append(order, i)
		nbrs, ds := neighborsOf(i)
		core[i] = coreDistance(ds)
		if math.IsInf(core[i], 1) {
			continue
		}
		seeds := &seedHeap{}
		heap.Init(seeds)
		updateSeeds := func(p int, pCore float64, nbrIdx []int, nbrDist []float64) {
			for k, q := range nbrIdx {
				if processed[q] {
					continue
				}
				newReach := math.Max(pCore, nbrDist[k])
				if math.IsInf(reach[q], 1) {
					reach[q] = newReach
					heap.Push(seeds, seedItem{index: q, reach: newReach})
				} else if newReach < reach[q] {
					reach[q] = newReach
					heap.Push(seeds, seedItem{index: q, reach: newReach})
				}
			}
		}
		updateSeeds(i, core[i], nbrs, ds)
		for seeds.Len() > 0 {
			item := heap.Pop(seeds).(seedItem)
			q := item.index
			if processed[q] {
				continue
			}
			processed[q] = true
			order = append(order, q)
			nbrs2, ds2 := neighborsOf(q)
			core[q] = coreDistance(ds2)
			if !math.IsInf(core[q], 1) {
				updateSeeds(q, core[q], nbrs2, ds2)
			}
		}
	}

	o.Order = order
	o.Reachability = reach
	o.CoreDist = core

	// Extract clusters: a new cluster starts when reachability > ExtractEps
	// (undefined / Inf also starts a separator; core points with Inf reach start clusters).
	labels := make([]int, n)
	for i := range labels {
		labels[i] = NoiseLabel
	}
	clusterID := -1
	extract := opts.ExtractEps
	for _, idx := range order {
		r := reach[idx]
		if math.IsInf(r, 1) || r > extract {
			// Potential new cluster seed if it is a core point under ExtractEps neighborhood.
			nbrs, _ := neighborsOf(idx)
			if len(nbrs) >= opts.MinPts || (!math.IsInf(core[idx], 1) && core[idx] <= extract) {
				clusterID++
				labels[idx] = clusterID
			} else {
				labels[idx] = NoiseLabel
			}
			continue
		}
		if clusterID < 0 {
			clusterID = 0
		}
		labels[idx] = clusterID
	}

	return buildResult(n, labels, clusterID+1), nil
}

type seedItem struct {
	index int
	reach float64
}

type seedHeap []seedItem

func (h seedHeap) Len() int            { return len(h) }
func (h seedHeap) Less(i, j int) bool  { return h[i].reach < h[j].reach }
func (h seedHeap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *seedHeap) Push(x interface{}) { *h = append(*h, x.(seedItem)) }
func (h *seedHeap) Pop() interface{} {
	old := *h
	n := len(old)
	item := old[n-1]
	*h = old[:n-1]
	return item
}
