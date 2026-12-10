package gocluster

// Result is the output of a clustering run.
type Result struct {
	// Labels[i] is the cluster id of points[i]; NoiseLabel (-1) means noise.
	Labels []int
	// Clusters[k] holds point indices belonging to cluster k.
	Clusters [][]int
	// Noise holds point indices labeled as noise (density methods).
	Noise []int
	// CenterIndices are medoid/center point indices (when applicable).
	CenterIndices []int
	// Centers are vector centers (mean-mode KMeans); may be nil for medoid/density.
	Centers [][]float64
}

// NoiseLabel marks unclustered / noise points.
const NoiseLabel = -1

func buildResult(_ int, labels []int, _ int) *Result {
	maxID := -1
	for _, lb := range labels {
		if lb > maxID {
			maxID = lb
		}
	}
	if maxID < 0 {
		return &Result{Labels: labels, Clusters: nil, Noise: indicesOf(labels, NoiseLabel)}
	}
	clusters := make([][]int, maxID+1)
	noise := make([]int, 0)
	for i, lb := range labels {
		if lb == NoiseLabel {
			noise = append(noise, i)
			continue
		}
		if lb >= 0 {
			clusters[lb] = append(clusters[lb], i)
		}
	}
	return &Result{Labels: labels, Clusters: clusters, Noise: noise}
}

func indicesOf(labels []int, want int) []int {
	out := make([]int, 0)
	for i, lb := range labels {
		if lb == want {
			out = append(out, i)
		}
	}
	return out
}

// Clusterer fits a clustering model on points.
type Clusterer interface {
	Fit(points []Point) (*Result, error)
}
