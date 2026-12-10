package gocluster

import "math/rand"

// BiKMeans is bisecting K-Means: repeatedly split the highest-SSE cluster
// until K clusters are obtained (strategy aligned with clustering-master BiKMeans).
type BiKMeans struct {
	Opts KMeansOptions
}

func (bk BiKMeans) Fit(points []Point) (*Result, error) {
	opts := bk.Opts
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
	if k <= 1 {
		labels := make([]int, n)
		res := buildResult(n, labels, 1)
		res.CenterIndices = []int{medoidOf(points, rangeInts(n), opts.Distance)}
		return res, nil
	}

	clusters := [][]int{rangeInts(n)}
	rng := rand.New(rand.NewSource(opts.Seed))

	for len(clusters) < k {
		splitAt := maxSSECluster(points, clusters, opts.Distance)
		subset := clusters[splitAt]
		if len(subset) < 2 {
			break
		}
		left, right, err := bisectOnce(points, subset, opts, rng)
		if err != nil {
			return nil, err
		}
		if len(left) == 0 || len(right) == 0 {
			break
		}
		// Replace split cluster with both halves (standard bisecting K-Means).
		clusters[splitAt] = left
		clusters = append(clusters, right)
	}

	labels := make([]int, n)
	for c, members := range clusters {
		for _, i := range members {
			labels[i] = c
		}
	}
	res := buildResult(n, labels, len(clusters))
	centers := make([]int, len(clusters))
	for c, members := range clusters {
		centers[c] = medoidOf(points, members, opts.Distance)
	}
	res.CenterIndices = centers
	return res, nil
}

func bisectOnce(points []Point, subset []int, opts KMeansOptions, rng *rand.Rand) ([]int, []int, error) {
	subPoints := make([]Point, len(subset))
	for i, idx := range subset {
		subPoints[i] = points[idx]
	}
	inner := opts
	inner.K = 2
	inner.InitPlusPlus = true
	inner.Seed = rng.Int63()
	if inner.Centroid != CentroidMean {
		inner.Centroid = CentroidMedoid
	}
	res, err := (KMeans{Opts: inner}).Fit(subPoints)
	if err != nil {
		return nil, nil, err
	}
	if len(res.Clusters) < 2 {
		return subset, nil, nil
	}
	return mapSubset(subset, res.Clusters[0]), mapSubset(subset, res.Clusters[1]), nil
}

func mapSubset(subset, localIdx []int) []int {
	out := make([]int, len(localIdx))
	for i, li := range localIdx {
		out[i] = subset[li]
	}
	return out
}

func rangeInts(n int) []int {
	out := make([]int, n)
	for i := 0; i < n; i++ {
		out[i] = i
	}
	return out
}

func clusterSSE(points []Point, members []int, dist DistanceFunc) float64 {
	if len(members) == 0 {
		return 0
	}
	c := medoidOf(points, members, dist)
	var sum float64
	for _, i := range members {
		if i == c {
			continue
		}
		sum += dist(points[i].V, points[c].V)
	}
	return sum
}

func maxSSECluster(points []Point, clusters [][]int, dist DistanceFunc) int {
	best := 0
	bestSSE := -1.0
	for i, members := range clusters {
		if len(members) < 2 {
			continue
		}
		s := clusterSSE(points, members, dist)
		if s > bestSSE {
			bestSSE = s
			best = i
		}
	}
	return best
}
