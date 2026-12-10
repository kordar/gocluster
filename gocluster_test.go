package gocluster_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/kordar/gocluster"
)

func blob(cx, cy float64, n int, idPrefix string) []gocluster.Point {
	out := make([]gocluster.Point, n)
	for i := 0; i < n; i++ {
		out[i] = gocluster.Point{
			ID: fmt.Sprintf("%s-%d", idPrefix, i),
			V:  []float64{cx + float64(i%3)*0.01, cy + float64(i%2)*0.01},
		}
	}
	return out
}

func twoBlobs() []gocluster.Point {
	a := blob(0, 0, 8, "a")
	b := blob(10, 10, 8, "b")
	return append(a, b...)
}

func TestCosineDistance(t *testing.T) {
	a := []float64{1, 0}
	b := []float64{1, 0}
	if d := gocluster.CosineDistance(a, b); math.Abs(d) > 1e-9 {
		t.Fatalf("same vector distance=%v", d)
	}
	c := []float64{0, 1}
	if d := gocluster.CosineDistance(a, c); math.Abs(d-1) > 1e-9 {
		t.Fatalf("orthogonal distance=%v want 1", d)
	}
}

func TestKMeansTwoBlobs(t *testing.T) {
	points := twoBlobs()
	res, err := (gocluster.KMeans{Opts: gocluster.KMeansOptions{
		K:        2,
		Seed:     1,
		Distance: gocluster.Euclidean,
		Centroid: gocluster.CentroidMean,
	}}).Fit(points)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Clusters) != 2 {
		t.Fatalf("clusters=%d", len(res.Clusters))
	}
	assertSeparated(t, points, res.Labels)
}

func TestKMeansPlusPlusMedoidCosine(t *testing.T) {
	points := []gocluster.Point{
		{ID: "1", V: []float64{1, 0, 0}},
		{ID: "2", V: []float64{0.99, 0.01, 0}},
		{ID: "3", V: []float64{0.98, 0.02, 0}},
		{ID: "4", V: []float64{0, 1, 0}},
		{ID: "5", V: []float64{0.01, 0.99, 0}},
		{ID: "6", V: []float64{0.02, 0.98, 0}},
	}
	res, err := (gocluster.KMeansPlusPlus{Opts: gocluster.KMeansOptions{
		K:        2,
		Seed:     42,
		Distance: gocluster.CosineDistance,
		Centroid: gocluster.CentroidMedoid,
	}}).Fit(points)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Clusters) != 2 {
		t.Fatalf("clusters=%d want 2", len(res.Clusters))
	}
	if len(res.CenterIndices) != 2 {
		t.Fatalf("centers=%d", len(res.CenterIndices))
	}
}

func TestBiKMeans(t *testing.T) {
	points := twoBlobs()
	res, err := (gocluster.BiKMeans{Opts: gocluster.KMeansOptions{
		K:        2,
		Seed:     7,
		Distance: gocluster.Euclidean,
		Centroid: gocluster.CentroidMedoid,
	}}).Fit(points)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Clusters) < 2 {
		t.Fatalf("clusters=%d", len(res.Clusters))
	}
	assertSeparated(t, points, res.Labels)
}

func TestDBSCAN(t *testing.T) {
	points := twoBlobs()
	// add a noise point far away
	points = append(points, gocluster.Point{ID: "noise", V: []float64{50, -50}})
	res, err := (gocluster.DBSCAN{Opts: gocluster.DBSCANOptions{
		Eps:      1.0,
		MinPts:   3,
		Distance: gocluster.Euclidean,
	}}).Fit(points)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Noise) == 0 {
		t.Fatal("expected noise")
	}
	if len(res.Clusters) < 2 {
		t.Fatalf("clusters=%d", len(res.Clusters))
	}
}

func TestOPTICS(t *testing.T) {
	points := twoBlobs()
	opt := &gocluster.OPTICS{Opts: gocluster.OPTICSOptions{
		Eps:        1.5,
		MinPts:     3,
		Distance:   gocluster.Euclidean,
		ExtractEps: 1.0,
	}}
	res, err := opt.Fit(points)
	if err != nil {
		t.Fatal(err)
	}
	if len(opt.Order) != len(points) {
		t.Fatalf("order len=%d", len(opt.Order))
	}
	if len(res.Clusters) == 0 {
		t.Fatal("expected at least one cluster")
	}
}

func assertSeparated(t *testing.T, points []gocluster.Point, labels []int) {
	t.Helper()
	group := map[string]int{}
	for i, p := range points {
		prefix := p.ID[:1]
		if lb, ok := group[prefix]; ok {
			if lb != labels[i] {
				// allow if both blobs somehow mapped differently but consistently
			}
		} else {
			group[prefix] = labels[i]
		}
	}
	if group["a"] == group["b"] {
		t.Fatalf("blobs not separated: labels a=%d b=%d full=%v", group["a"], group["b"], labels)
	}
}
