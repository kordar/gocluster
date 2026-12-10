package gocluster

import (
	"fmt"
	"math"
	"math/rand"
)

// CentroidMode selects how cluster centers are updated.
type CentroidMode int

const (
	// CentroidMean updates centers as the arithmetic mean of member vectors.
	CentroidMean CentroidMode = iota
	// CentroidMedoid picks the member that minimizes sum of distances to others
	// (same idea as clustering-master GetCenterByCompareSum, but with DistanceFunc).
	CentroidMedoid
)

// KMeansOptions configures KMeans / KMeansPlusPlus.
type KMeansOptions struct {
	K            int
	MaxIter      int
	Distance     DistanceFunc
	Centroid     CentroidMode
	Seed         int64
	InitIndices  []int // optional fixed initial center indices
	InitPlusPlus bool  // use k-means++ seeding when InitIndices is empty
}

func (o *KMeansOptions) normalize() error {
	if o.K <= 0 {
		return fmt.Errorf("gocluster: K must be > 0")
	}
	if o.MaxIter <= 0 {
		o.MaxIter = 100
	}
	if o.Distance == nil {
		o.Distance = Euclidean
	}
	return nil
}

// KMeans partitions points into K clusters.
type KMeans struct {
	Opts KMeansOptions
}

func (km KMeans) Fit(points []Point) (*Result, error) {
	opts := km.Opts
	if err := opts.normalize(); err != nil {
		return nil, err
	}
	if err := validatePoints(points); err != nil {
		return nil, err
	}
	n := len(points)
	k := opts.K
	if k > n {
		k = n
	}

	rng := rand.New(rand.NewSource(opts.Seed))
	centersIdx, centersVec, err := initCenters(points, k, opts, rng)
	if err != nil {
		return nil, err
	}

	labels := make([]int, n)
	for iter := 0; iter < opts.MaxIter; iter++ {
		changed := assignLabels(points, labels, centersIdx, centersVec, opts)
		newIdx, newVec := updateCenters(points, labels, k, opts)
		if opts.Centroid == CentroidMedoid {
			if !changed && sameInts(centersIdx, newIdx) {
				centersIdx = newIdx
				break
			}
			centersIdx = newIdx
			centersVec = nil
		} else {
			if !changed && sameVectors(centersVec, newVec) {
				centersVec = newVec
				break
			}
			centersVec = newVec
			centersIdx = nil
		}
	}

	res := buildResult(n, labels, k)
	res.CenterIndices = centersIdx
	res.Centers = centersVec
	return res, nil
}

func initCenters(points []Point, k int, opts KMeansOptions, rng *rand.Rand) ([]int, [][]float64, error) {
	n := len(points)
	if len(opts.InitIndices) > 0 {
		if len(opts.InitIndices) != k {
			return nil, nil, fmt.Errorf("gocluster: InitIndices len %d != K %d", len(opts.InitIndices), k)
		}
		idx := append([]int(nil), opts.InitIndices...)
		if opts.Centroid == CentroidMedoid {
			return idx, nil, nil
		}
		vecs := make([][]float64, k)
		for i, id := range idx {
			vecs[i] = append([]float64(nil), points[id].V...)
		}
		return idx, vecs, nil
	}

	if opts.InitPlusPlus {
		idx := kmeansPlusPlusSeed(points, k, opts.Distance, rng)
		if opts.Centroid == CentroidMedoid {
			return idx, nil, nil
		}
		vecs := make([][]float64, k)
		for i, id := range idx {
			vecs[i] = append([]float64(nil), points[id].V...)
		}
		return idx, vecs, nil
	}

	// Take first K distinct samples (legacy clustering-master KMeans behavior),
	// shuffled for less bias when Seed != 0.
	perm := rng.Perm(n)
	idx := make([]int, k)
	for i := 0; i < k; i++ {
		idx[i] = perm[i]
	}
	if opts.Centroid == CentroidMedoid {
		return idx, nil, nil
	}
	vecs := make([][]float64, k)
	for i, id := range idx {
		vecs[i] = append([]float64(nil), points[id].V...)
	}
	return idx, vecs, nil
}

func kmeansPlusPlusSeed(points []Point, k int, dist DistanceFunc, rng *rand.Rand) []int {
	n := len(points)
	centers := make([]int, 0, k)
	centers = append(centers, rng.Intn(n))
	d2 := make([]float64, n)
	for len(centers) < k {
		var sum float64
		for i := 0; i < n; i++ {
			_, d := nearest(points, i, centers, dist)
			d2[i] = d * d
			sum += d2[i]
		}
		if sum == 0 {
			// All points coincide; fill remaining arbitrarily.
			for i := 0; i < n && len(centers) < k; i++ {
				if !containsInt(centers, i) {
					centers = append(centers, i)
				}
			}
			break
		}
		r := rng.Float64() * sum
		var acc float64
		chosen := n - 1
		for i := 0; i < n; i++ {
			acc += d2[i]
			if acc >= r {
				chosen = i
				break
			}
		}
		if !containsInt(centers, chosen) {
			centers = append(centers, chosen)
		} else {
			for i := 0; i < n; i++ {
				if !containsInt(centers, i) {
					centers = append(centers, i)
					break
				}
			}
		}
	}
	return centers
}

func assignLabels(points []Point, labels []int, centersIdx []int, centersVec [][]float64, opts KMeansOptions) bool {
	changed := false
	dist := opts.Distance
	for i := range points {
		var best int
		if centersVec != nil {
			best, _ = nearestVector(points[i].V, centersVec, dist)
		} else {
			c, _ := nearest(points, i, centersIdx, dist)
			best = indexOfInt(centersIdx, c)
		}
		if labels[i] != best {
			changed = true
			labels[i] = best
		}
	}
	return changed
}

func updateCenters(points []Point, labels []int, k int, opts KMeansOptions) ([]int, [][]float64) {
	members := make([][]int, k)
	for i, lb := range labels {
		if lb >= 0 && lb < k {
			members[lb] = append(members[lb], i)
		}
	}
	if opts.Centroid == CentroidMedoid {
		idx := make([]int, k)
		for c := 0; c < k; c++ {
			if len(members[c]) == 0 {
				idx[c] = 0
				continue
			}
			idx[c] = medoidOf(points, members[c], opts.Distance)
		}
		return idx, nil
	}
	dim := len(points[0].V)
	vecs := make([][]float64, k)
	for c := 0; c < k; c++ {
		v := make([]float64, dim)
		if len(members[c]) == 0 {
			vecs[c] = v
			continue
		}
		for _, i := range members[c] {
			for d := 0; d < dim; d++ {
				v[d] += points[i].V[d]
			}
		}
		inv := 1 / float64(len(members[c]))
		for d := 0; d < dim; d++ {
			v[d] *= inv
		}
		vecs[c] = v
	}
	return nil, vecs
}

func medoidOf(points []Point, members []int, dist DistanceFunc) int {
	best := members[0]
	bestSum := math.Inf(1)
	for _, i := range members {
		var sum float64
		for _, j := range members {
			if i == j {
				continue
			}
			sum += dist(points[i].V, points[j].V)
		}
		if sum < bestSum {
			bestSum = sum
			best = i
		}
	}
	return best
}

func containsInt(xs []int, v int) bool {
	for _, x := range xs {
		if x == v {
			return true
		}
	}
	return false
}

func indexOfInt(xs []int, v int) int {
	for i, x := range xs {
		if x == v {
			return i
		}
	}
	return 0
}

func sameInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func sameVectors(a, b [][]float64) bool {
	if len(a) != len(b) {
		return false
	}
	const eps = 1e-12
	for i := range a {
		if len(a[i]) != len(b[i]) {
			return false
		}
		for j := range a[i] {
			if math.Abs(a[i][j]-b[i][j]) > eps {
				return false
			}
		}
	}
	return true
}

// KMeansPlusPlus is KMeans with k-means++ seeding.
type KMeansPlusPlus struct {
	Opts KMeansOptions
}

func (km KMeansPlusPlus) Fit(points []Point) (*Result, error) {
	opts := km.Opts
	opts.InitPlusPlus = true
	return (KMeans{Opts: opts}).Fit(points)
}
