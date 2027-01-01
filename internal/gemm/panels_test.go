package gemm

import (
	"math"
	"math/rand"
	"runtime"
	"testing"

	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/gonum"
)

func randomFloats(r *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(r.NormFloat64())
	}
	return s
}

// The result is compared with a simple calculation, and nothing outside of the matrix may change.
func TestMultiplyPanels(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4))
	// The long and the large products are done in several rounds
	defer func(shared, rows int) { maxShared, maxRows = shared, rows }(maxShared, maxRows)
	maxShared, maxRows = 1<<15, mc+2*mr
	r := rand.New(rand.NewSource(1))
	sizes := [][3]int{{1, 1, 1}, {8, 12, 5}, {6, 16, 5}, {7, 11, 3}, {9, 13, 300}, {13, 33, 9}, {16, 24, 257}, {130, 1, 40}, {1, 130, 40}, {137, 101, 70}, {3, 3100, 4}, {4, 5, 0}, {200, 97, 513}, {4, 2500, 30}, {17, 301, 270}, {70, 500, 300}, {20, 90, 1500}, {90, 70, 1100}, {120, 40, 700}, {200, 410, 20}}
	for _, s := range sizes {
		m, n, k := s[0], s[1], s[2]
		for i := 0; i < 8; i++ {
			transA, transB, gap := i&1 != 0, i&2 != 0, i>>2*3
			alpha, beta := []float32{1, -0.5}[i&1], []float32{0, 1, 2, 0}[i&3]
			matrix := func(rows, cols int, trans bool) panelSource {
				if trans {
					rows, cols = cols, rows
				}
				return panelSource{randomFloats(r, rows*(cols+gap)), cols + gap, trans}
			}
			at := func(m panelSource, i, j int) float64 {
				if m.Trans {
					i, j = j, i
				}
				return float64(m.Data[i*m.Stride+j])
			}
			a, b := matrix(m, k, transA), matrix(k, n, transB)
			ldc := n + gap
			c := randomFloats(r, m*ldc)
			before := append([]float32(nil), c...)
			if beta == 0 {
				c[0] = float32(math.NaN())
			}
			multiplyPanels(runtime.GOMAXPROCS(0), m, n, k, alpha, a, b, beta, c, ldc)
			for y := 0; y < m; y++ {
				for x := 0; x < ldc; x++ {
					got, want := float64(c[y*ldc+x]), float64(before[y*ldc+x])
					if x < n {
						want *= float64(beta)
						for l := 0; l < k; l++ {
							want += float64(alpha) * at(a, y, l) * at(b, l, x)
						}
					}
					if !(math.Abs(got-want) <= 2e-6*float64(k+10)) {
						t.Fatalf("%v, transposed %t %t, gap %d: element (%d, %d) is %v instead of %v", s, transA, transB, gap, y, x, got, want)
					}
				}
			}
		}
	}
}

// Sgemm has the same results as Gonum on both sides of the limits of usePanels.
func TestSgemm_dispatch(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	random := func(n int) []float32 {
		a := make([]float32, n)
		for i := range a {
			a[i] = float32(r.NormFloat64())
		}
		return a
	}
	used := make(map[bool]int)
	for _, s := range [][3]int{{1, 1, 300}, {1, 100, 77}, {3, 40, 50}, {4, 8, 127}, {4, 8, 128}, {8, 8, 64}, {8, 11, 7}, {60, 11, 7}, {60, 11, 8},
		{60, 12, 7}, {23, 256, 256}, {24, 256, 256}, {33, 25, 300}} {
		m, n, k := s[0], s[1], s[2]
		for _, tA := range []blas.Transpose{blas.NoTrans, blas.Trans} {
			for _, tB := range []blas.Transpose{blas.NoTrans, blas.Trans} {
				lda, ldb, ldc := k+2, n+1, n+3
				rowsA, rowsB := m, k
				if tA == blas.Trans {
					lda, rowsA = m+2, k
				}
				if tB == blas.Trans {
					ldb, rowsB = k+1, n
				}
				used[usePanels(tB != blas.NoTrans, m, n, k)]++
				a, b, c := random(rowsA*lda), random(rowsB*ldb), random(m*ldc)
				for _, f := range [][2]float32{{1, 0}, {1, 1}, {-0.5, 2}} {
					want, got := append([]float32(nil), c...), append([]float32(nil), c...)
					gonum.Implementation{}.Sgemm(tA, tB, m, n, k, f[0], a, lda, b, ldb, f[1], want, ldc)
					other := append([]float32(nil), c...)
					Implementation{}.Sgemm(tA, tB, m, n, k, f[0], a, lda, b, ldb, f[1], got, ldc)
					Default{}.Sgemm(tA, tB, m, n, k, f[0], a, lda, b, ldb, f[1], other, ldc)
					for i := range want {
						if d := math.Max(math.Abs(float64(want[i]-got[i])), math.Abs(float64(want[i]-other[i]))); !(d <= 1e-6*float64(k+10)) {
							t.Fatalf("%v, transposed %c %c, factors %v: element %d is %v and %v, expected %v", s, tA, tB, f, i, got[i], other[i], want[i])
						}
					}
				}
			}
		}
	}
	if hasKernel && (used[true] == 0 || used[false] == 0) {
		t.Errorf("only one side of the limits was tested: %v", used)
	}
}
