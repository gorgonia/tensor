package gemm

import (
	"math/rand"
	"runtime"
	"slices"
	"sync"
	"testing"

	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/gonum"
)

func testMultiply[T float32 | float64](t *testing.T, r *rand.Rand, m, n, k int, transA, transB bool) {
	// matrix returns a random matrix with gaps between its rows
	matrix := func(rows, cols int, trans bool) (operand[T], func(i, j int) T) {
		if trans {
			rows, cols = cols, rows
		}
		stride := cols + r.Intn(3)
		data := make([]T, (rows-1)*stride+cols)
		for i := range data {
			data[i] = T(r.Intn(19) - 9) // the sums are exact
		}
		return newOperand(data, stride, trans), func(i, j int) T {
			if trans {
				i, j = j, i
			}
			return data[i*stride+j]
		}
	}
	a, atA := matrix(m, k, transA)
	b, atB := matrix(k, n, transB)
	stride := n + r.Intn(3)
	c := make([]T, (m-1)*stride+n)
	for i := range c {
		c[i] = 1000
	}
	multiply(runtime.GOMAXPROCS(0), m, n, k, a, b, c, stride)
	for i := range c {
		row, col := i/stride, i%stride
		want := T(1000) // the elements in the gaps stay as they are
		if col < n {
			want = 0
			for l := 0; l < k; l++ {
				want += atA(row, l) * atB(l, col)
			}
		}
		if c[i] != want {
			t.Errorf("%T (%d, %d) * (%d, %d), transposed: %v, %v: element (%d, %d) is %v, want %v", want, m, k, k, n, transA, transB, row, col, c[i], want)
			return
		}
	}
}

func TestMultiply(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4)) // test the goroutines on computers with one core too
	sizes := [][3]int{
		{split * 2, 30, 40}, {30, split*2 + 1, 40}, {split + 1, split + 3, split},
		{9, 10, maxDepth}, {9, 10, maxDepth + 1}, {5, maxCols, 3}, {5, maxCols + 5, 3}, {70, maxCols + 1, 20},
	}
	for m := 1; m <= 9; m++ {
		for n := 1; n <= 9; n++ {
			sizes = append(sizes, [3]int{m, n, 1 + r.Intn(9)})
		}
	}
	for _, s := range sizes {
		for _, transA := range []bool{false, true} {
			for _, transB := range []bool{false, true} {
				testMultiply[float32](t, r, s[0], s[1], s[2], transA, transB)
				testMultiply[float64](t, r, s[0], s[1], s[2], transA, transB)
			}
		}
	}
}

// The results and the panics are the same as those of Gonum. The products are exact, because the numbers are integers.
func TestImplementation(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	random := func(n int) []float64 {
		retVal := make([]float64, n)
		for i := range retVal {
			retVal[i] = float64(r.Intn(19) - 9)
		}
		return retVal
	}
	single := func(a []float64) []float32 {
		retVal := make([]float32, len(a))
		for i, v := range a {
			retVal[i] = float32(v)
		}
		return retVal
	}
	type level3 interface {
		blas.Float32Level3
		blas.Float64Level3
	}
	type args struct {
		tA, tB                             blas.Transpose
		m, n, k, lda, ldb, ldc, la, lb, lc int
		alpha, beta                        float64
	}
	valid := args{blas.NoTrans, blas.NoTrans, 9, 10, 11, 11, 10, 10, 99, 110, 90, 1, 0}
	large := args{blas.NoTrans, blas.NoTrans, 60, 20, 30, 30, 20, 20, 60 * 30, 30 * 20, 60 * 20, 1, 0}
	for name, change := range map[string]func(*args){
		"product":    func(*args) {},
		"transposed": func(x *args) { x.tA, x.tB, x.lda, x.ldb = blas.Trans, blas.ConjTrans, x.m, x.k },
		"strides": func(x *args) {
			x.lda, x.ldb, x.ldc = x.k+2, x.n+4, x.n+5
			x.la, x.lb, x.lc = x.lda*x.m, x.ldb*x.k, x.ldc*x.m
		},
		"alpha":          func(x *args) { x.alpha = 2 },
		"beta":           func(x *args) { x.beta = 1 },
		"few rows":       func(x *args) { x.m = 2 },
		"few columns":    func(x *args) { x.n = 1 },
		"k is 0":         func(x *args) { x.k = 0 },
		"m is 0":         func(x *args) { x.m = 0 },
		"negative m":     func(x *args) { x.m = -1 },
		"negative k":     func(x *args) { x.k = -1 },
		"negative n, k":  func(x *args) { x.n, x.k = -20, -20 },
		"bad transpose":  func(x *args) { x.tA = 'x' },
		"bad stride a":   func(x *args) { x.lda = x.k - 1 },
		"bad stride b":   func(x *args) { x.ldb = x.n - 1 },
		"bad stride c":   func(x *args) { x.ldc = x.n - 1 },
		"a is too short": func(x *args) { x.la-- },
		"b is too short": func(x *args) { x.lb-- },
		"c is too short": func(x *args) { x.lc-- },
	} {
		for _, x := range []args{valid, large} {
			change(&x)
			a, b, c := random(x.la), random(x.lb), random(x.lc)
			run := func(impl level3) (d []float64, s []float32, panicked interface{}) {
				defer func() { panicked = recover() }()
				d, s = append(d, c...), single(c)
				impl.Sgemm(x.tA, x.tB, x.m, x.n, x.k, float32(x.alpha), single(a), x.lda, single(b), x.ldb, float32(x.beta), s, x.ldc)
				impl.Dgemm(x.tA, x.tB, x.m, x.n, x.k, x.alpha, a, x.lda, b, x.ldb, x.beta, d, x.ldc)
				return
			}
			wantD, wantS, wantPanic := run(gonum.Implementation{})
			for _, impl := range []level3{Implementation{}, Default{}} {
				gotD, gotS, gotPanic := run(impl)
				if gotPanic != wantPanic {
					t.Errorf("%T, %s, %d×%d: panic %v, want %v", impl, name, x.m, x.n, gotPanic, wantPanic)
				}
				if !slices.Equal(gotD, wantD) || !slices.Equal(gotS, wantS) {
					t.Errorf("%T, %s, %d×%d: the result is not the one of Gonum", impl, name, x.m, x.n)
				}
			}
		}
	}
}

// Products in different goroutines, and of different types, do not share a buffer at the same time.
func TestMultiply_concurrent(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4))
	var wg sync.WaitGroup
	for w := 0; w < 8; w++ {
		r := rand.New(rand.NewSource(int64(w)))
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 20; i++ {
				testMultiply[float32](t, r, 1+r.Intn(70), 1+r.Intn(70), 1+r.Intn(70), false, true)
				testMultiply[float64](t, r, 1+r.Intn(70), 1+r.Intn(70), 1+r.Intn(70), true, false)
			}
		}()
	}
	wg.Wait()
}
