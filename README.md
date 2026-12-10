# gocluster

Go 聚类算法库：面向特征向量的可复用实现。

## 算法

| API | 说明 |
|-----|------|
| `KMeans` | K-Means（均值 / 中心点 medoid） |
| `KMeansPlusPlus` | k-means++ 初始化 |
| `BiKMeans` | 二分 K-Means（反复拆最大 SSE 簇） |
| `DBSCAN` | 密度聚类，噪声标为 `-1` |
| `OPTICS` | 可达排序 + `ExtractEps` 切簇 |

距离默认欧氏；图像/特征场景建议 `CosineDistance`（`1 - cosine`）。

## 快速使用

```go
package main

import (
	"fmt"

	"github.com/kordar/gocluster"
)

func main() {
	points := []gocluster.Point{
		{ID: "a1", V: []float64{0.1, 0.2}},
		{ID: "a2", V: []float64{0.12, 0.18}},
		{ID: "b1", V: []float64{5.0, 5.1}},
		{ID: "b2", V: []float64{5.2, 4.9}},
	}

	res, err := (gocluster.KMeansPlusPlus{Opts: gocluster.KMeansOptions{
		K:        2,
		Seed:     1,
		Distance: gocluster.CosineDistance, // 或 Euclidean
		Centroid: gocluster.CentroidMedoid,
	}}).Fit(points)
	if err != nil {
		panic(err)
	}
	fmt.Println(res.Labels, res.Clusters, res.CenterIndices)
}
```

密度聚类：

```go
res, err := (gocluster.DBSCAN{Opts: gocluster.DBSCANOptions{
	Eps: 0.15, MinPts: 3, Distance: gocluster.CosineDistance,
}}).Fit(points)
```

## 模块路径

```text
github.com/kordar/gocluster
```
