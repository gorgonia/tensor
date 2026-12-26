package gemm

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"

	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/gonum"
)

// numbers returns small random integers, whose sums are exact.
func numbers[T float32 | float64](r *rand.Rand, n int) []T {
	data := make([]T, n)
	for i := range data {
		data[i] = T(r.Intn(19) - 9)
	}
	return data
}

func outcome(f func()) (msg string) {
	defer func() { msg = fmt.Sprint(recover()) }()
	f()
	return
}

func testDot[T float32 | float64](t *testing.T, got, want func(n int, x []T, incX int, y []T, incY int) T) {
	r := rand.New(rand.NewSource(1))
	for n := -1; n <= 40; n++ {
		for _, inc := range [][2]int{{1, 1}, {1, 2}, {3, 1}, {-1, 1}, {1, -2}, {0, 1}, {1, 0}} {
			for _, missing := range []int{0, 1} { // slices that are too short
				x := numbers[T](r, max(0, max(1, inc[0], -inc[0])*n+2*(1-missing)-missing))
				y := numbers[T](r, max(0, max(1, inc[1], -inc[1])*n+3*(1-missing)))
				var g, w T
				gotMsg := outcome(func() { g = got(n, x, inc[0], y, inc[1]) })
				wantMsg := outcome(func() { w = want(n, x, inc[0], y, inc[1]) })
				if g != w || gotMsg != wantMsg {
					t.Errorf("%T, n %d, steps %v, %d and %d elements: %v (%s), want %v (%s)", g, n, inc, len(x), len(y), g, gotMsg, w, wantMsg)
				}
			}
		}
	}

	// every element is used, wherever it is
	for n := 1; n <= 20; n++ {
		for i := 0; i < n; i++ {
			for _, special := range []float64{math.NaN(), math.Inf(1)} {
				x, zeros := make([]T, n), make([]T, n)
				x[i] = T(special)
				if s := got(n, x, 1, zeros, 1); s == s {
					t.Errorf("%T: %v at %d of %d times zero: %v", s, special, i, n, s)
				}
			}
		}
	}
}

func TestDot(t *testing.T) {
	testDot(t, Implementation{}.Sdot, gonum.Implementation{}.Sdot)
	testDot(t, Implementation{}.Ddot, gonum.Implementation{}.Ddot)
}

type gemv[T float32 | float64] func(tA blas.Transpose, m, n int, alpha T, a []T, lda int, x []T, incX int, beta T, y []T, incY int)

func testGemv[T float32 | float64](t *testing.T, got, want gemv[T]) {
	r := rand.New(rand.NewSource(1))
	calls := []struct {
		trans       blas.Transpose
		alpha, beta T
		incX, incY  int
	}{
		{blas.NoTrans, 1, 0, 1, 1}, {blas.NoTrans, 1, 0, 1, 3}, {blas.NoTrans, 1, 0, 1, -2}, {blas.NoTrans, 1, 0, 2, 1},
		{blas.NoTrans, 1, 0, -1, 1}, {blas.NoTrans, 2, 0, 1, 1}, {blas.NoTrans, 0, 0, 1, 1}, {blas.NoTrans, 1, 1, 1, 1},
		{blas.NoTrans, 1, 0, 0, 1}, {blas.NoTrans, 1, 0, 1, 0},
		{blas.Trans, 1, 0, 1, 1}, {blas.ConjTrans, 1, 0, 1, 2}, {0, 1, 0, 1, 1},
	}
	for _, c := range calls {
		for m := -1; m <= 5; m++ {
			for _, n := range []int{-1, 0, 1, 2, 7, 8, 9, 23} {
				for _, wrong := range []string{"", "a", "x", "y", "stride"} { // slices that are too short
					rows, cols := max(m, 0), max(n, 0)
					lda := max(1, cols) + r.Intn(3)
					lenX, lenY := cols, rows
					if c.trans != blas.NoTrans {
						lenX, lenY = rows, cols
					}
					size := func(name string, n int) int {
						if name == wrong {
							n--
						}
						return max(n, 0)
					}
					a := numbers[T](r, size("a", (rows-1)*lda+cols))
					x := numbers[T](r, size("x", (lenX-1)*max(c.incX, -c.incX)+1))
					y := numbers[T](r, size("y", (lenY-1)*max(c.incY, -c.incY)+1))
					if wrong == "stride" {
						lda = cols - 1
					}
					g, w := slices.Clone(y), slices.Clone(y)
					gotMsg := outcome(func() { got(c.trans, m, n, c.alpha, a, lda, x, c.incX, c.beta, g, c.incY) })
					wantMsg := outcome(func() { want(c.trans, m, n, c.alpha, a, lda, x, c.incX, c.beta, w, c.incY) })
					if !slices.Equal(g, w) || gotMsg != wantMsg {
						t.Errorf("%T (%d, %d) %+v, wrong %q: %v (%s), want %v (%s)", c.alpha, m, n, c, wrong, g, gotMsg, w, wantMsg)
					}
				}
			}
		}
	}
}

func TestGemv(t *testing.T) {
	testGemv(t, Implementation{}.Sgemv, gonum.Implementation{}.Sgemv)
	testGemv(t, Implementation{}.Dgemv, gonum.Implementation{}.Dgemv)
}
