package gocluster

import "fmt"

// Point is a labeled feature vector used by all clusterers.
type Point struct {
	ID string
	V  []float64
}

func (p Point) dim() int { return len(p.V) }

func validatePoints(points []Point) error {
	if len(points) == 0 {
		return fmt.Errorf("gocluster: empty points")
	}
	dim := len(points[0].V)
	if dim == 0 {
		return fmt.Errorf("gocluster: empty vector")
	}
	seen := make(map[string]struct{}, len(points))
	for i, p := range points {
		if len(p.V) != dim {
			return fmt.Errorf("gocluster: point %d dim %d != %d", i, len(p.V), dim)
		}
		id := p.ID
		if id == "" {
			id = fmt.Sprintf("#%d", i)
			points[i].ID = id
		}
		if _, ok := seen[id]; ok {
			return fmt.Errorf("gocluster: duplicate point id %q", id)
		}
		seen[id] = struct{}{}
	}
	return nil
}
