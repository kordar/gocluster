// Package gocluster provides reusable clustering algorithms for feature vectors.
//
// Supported methods:
//   - KMeans / KMeansPlusPlus (mean or medoid centers)
//   - BiKMeans (bisecting K-Means)
//   - DBSCAN
//   - OPTICS (ordering + ExtractEps cluster cut)
//
// Distance is pluggable; CosineDistance is the default choice when migrating
// from the historical clustering-master image-feature pipeline.
package gocluster
