package gocluster

import "math"

// DistanceFunc returns a non-negative distance; smaller means closer.
type DistanceFunc func(a, b []float64) float64

// Euclidean distance.
func Euclidean(a, b []float64) float64 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var sum float64
	for i := 0; i < n; i++ {
		d := a[i] - b[i]
		sum += d * d
	}
	for i := n; i < len(a); i++ {
		sum += a[i] * a[i]
	}
	for i := n; i < len(b); i++ {
		sum += b[i] * b[i]
	}
	return math.Sqrt(sum)
}

// CosineSimilarity returns cosine similarity in [-1, 1]. Zero vectors yield 0.
func CosineSimilarity(a, b []float64) float64 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var dot, na, nb float64
	for i := 0; i < n; i++ {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	for i := n; i < len(a); i++ {
		na += a[i] * a[i]
	}
	for i := n; i < len(b); i++ {
		nb += b[i] * b[i]
	}
	den := math.Sqrt(na) * math.Sqrt(nb)
	if den == 0 {
		return 0
	}
	return dot / den
}

// CosineDistance is 1 - cosine similarity (range roughly [0, 2]).
// Matches the original clustering-master metric for density methods.
func CosineDistance(a, b []float64) float64 {
	return 1 - CosineSimilarity(a, b)
}

func nearest(points []Point, idx int, centers []int, dist DistanceFunc) (bestCenter int, bestDist float64) {
	bestCenter = centers[0]
	bestDist = dist(points[idx].V, points[bestCenter].V)
	for _, c := range centers[1:] {
		d := dist(points[idx].V, points[c].V)
		if d < bestDist {
			bestDist = d
			bestCenter = c
		}
	}
	return bestCenter, bestDist
}

func nearestVector(v []float64, centers [][]float64, dist DistanceFunc) (best int, bestDist float64) {
	best = 0
	bestDist = dist(v, centers[0])
	for i := 1; i < len(centers); i++ {
		d := dist(v, centers[i])
		if d < bestDist {
			bestDist = d
			best = i
		}
	}
	return best, bestDist
}
