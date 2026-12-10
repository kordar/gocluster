package gocluster

import "fmt"

// DBSCANOptions configures DBSCAN.
type DBSCANOptions struct {
	Eps      float64
	MinPts   int
	Distance DistanceFunc
}

func (o *DBSCANOptions) normalize() error {
	if o.Eps < 0 {
		return fmt.Errorf("gocluster: Eps must be >= 0")
	}
	if o.MinPts <= 0 {
		o.MinPts = 3
	}
	if o.Distance == nil {
		o.Distance = Euclidean
	}
	return nil
}

// DBSCAN density-based clustering. Unassigned points stay NoiseLabel (-1).
// MinPts counts neighbors within Eps excluding the point itself (same as
// clustering-master DbScan).
type DBSCAN struct {
	Opts DBSCANOptions
}

func (d DBSCAN) Fit(points []Point) (*Result, error) {
	opts := d.Opts
	if err := opts.normalize(); err != nil {
		return nil, err
	}
	if err := validatePoints(points); err != nil {
		return nil, err
	}
	n := len(points)
	labels := make([]int, n)
	for i := range labels {
		labels[i] = NoiseLabel
	}
	visited := make([]bool, n)
	clusterID := 0

	neighborsOf := func(i int) []int {
		out := make([]int, 0)
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			if opts.Distance(points[i].V, points[j].V) <= opts.Eps {
				out = append(out, j)
			}
		}
		return out
	}

	for i := 0; i < n; i++ {
		if visited[i] {
			continue
		}
		visited[i] = true
		seeds := neighborsOf(i)
		if len(seeds) < opts.MinPts {
			labels[i] = NoiseLabel
			continue
		}
		labels[i] = clusterID
		queue := append([]int(nil), seeds...)
		seen := make(map[int]struct{}, len(seeds))
		for _, s := range seeds {
			seen[s] = struct{}{}
		}
		for len(queue) > 0 {
			j := queue[0]
			queue = queue[1:]
			if !visited[j] {
				visited[j] = true
				nbrs := neighborsOf(j)
				if len(nbrs) >= opts.MinPts {
					for _, nb := range nbrs {
						if _, ok := seen[nb]; ok {
							continue
						}
						seen[nb] = struct{}{}
						queue = append(queue, nb)
					}
				}
			}
			if labels[j] == NoiseLabel {
				labels[j] = clusterID
			}
		}
		clusterID++
	}

	return buildResult(n, labels, clusterID), nil
}
