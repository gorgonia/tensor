package tensor

import (
	"fmt"
	"math"
	"runtime"
	"runtime/metrics"
	"testing"

	"github.com/stretchr/testify/require"
	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/blas64"
	"gonum.org/v1/gonum/blas/gonum"
	"gorgonia.org/tensor/internal/gemm"
)

// goroutinesOf calls fn and returns how many goroutines it starts. It returns false if this version of Go doesn't count them.
func goroutinesOf(fn func()) (started int, ok bool) {
	count := []metrics.Sample{{Name: "/sched/goroutines-created:goroutines"}}
	metrics.Read(count)
	if count[0].Value.Kind() == metrics.KindBad {
		fn()
		return 0, false
	}
	before := count[0].Value.Uint64()
	fn()
	metrics.Read(count)
	return int(count[0].Value.Uint64() - before), true
}

func TestStdEng_WithMaxProcs(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(8))
	runtime.GC() // starts goroutines of its own when it runs for the first time after that
	for _, dt := range []Dtype{Float32, Float64} {
		tensor := func(e Engine, shape ...int) *Dense {
			return New(WithShape(shape...), WithBacking(Range(dt, 0, Shape(shape).TotalSize())), WithEngine(e))
		}
		for name, op := range map[string]func(e Engine) func() (Tensor, error){
			"MatMul": func(e Engine) func() (Tensor, error) {
				a, b := tensor(e, 300, 200), tensor(e, 200, 310)
				return func() (Tensor, error) { return MatMul(a, b) }
			},
			"Contract": func(e Engine) func() (Tensor, error) {
				a, b := tensor(e, 30, 10, 200), tensor(e, 200, 310)
				return func() (Tensor, error) { return Contract(a, b, []int{2}, []int{0}) }
			},
			"Transpose": func(e Engine) func() (Tensor, error) {
				a := tensor(e, 400, 500)
				return func() (Tensor, error) { return Transpose(a, 1, 0) }
			},
			"SoftMax": func(e Engine) func() (Tensor, error) {
				a := tensor(e, 400, 500)
				return func() (Tensor, error) { return SoftMax(a, 1) }
			},
			"SoftMaxB": func(e Engine) func() (Tensor, error) {
				a, b := tensor(e, 400, 500), tensor(e, 400, 500)
				return func() (Tensor, error) { return SoftMaxB(a, b, 0) }
			},
			"SoftMaxB of SoftMax": func(e Engine) func() (Tensor, error) {
				a, b := tensor(e, 400, 500), tensor(StdEng{}, 400, 500)
				return func() (Tensor, error) {
					y, err := SoftMax(a, 1)
					if err != nil {
						return nil, err
					}
					return SoftMaxB(y, b, 1)
				}
			},
		} {
			want, err := op(StdEng{})()
			require.NoError(t, err)
			for _, procs := range []int{-1, 0, 1, 2, 3, 100} {
				t.Run(fmt.Sprintf("%s %v %d", name, dt, procs), func(t *testing.T) {
					e := StdEng{}.WithMaxProcs(procs)
					f := op(e)
					var got Tensor
					var err error
					started, ok := goroutinesOf(func() { got, err = f() })
					require.NoError(t, err)
					require.Equal(t, want.Shape(), got.Shape())
					require.Equal(t, want.Data(), got.Data())
					require.Equal(t, e, got.Engine())
					if !ok {
						return
					}
					switch procs {
					case -1, 0, 100:
						require.NotZero(t, started)
					case 1:
						require.Zero(t, started)
					default:
						require.NotZero(t, started)
						require.LessOrEqual(t, started, 2*procs) // the product packs a matrix in parallel before
					}
				})
			}
		}
	}
}

// The results have the engine of the first operand, so the limit also applies to the operations that use them.
func TestStdEng_WithMaxProcs_results(t *testing.T) {
	e := StdEng{}.WithMaxProcs(2)
	dense := func(dt Dtype, shape ...int) *Dense {
		return New(WithShape(shape...), WithBacking(Random(dt, Shape(shape).TotalSize())), WithEngine(e))
	}
	a, b, square, vector := dense(Float32, 4, 5), dense(Float32, 4, 5), dense(Float64, 4, 4), dense(Float32, 5)
	scalar := New(FromScalar(float32(2)), WithEngine(e))
	unlimited := New(WithShape(5, 4), WithBacking(Random(Float32, 20)))
	indices := New(WithBacking([]int{0, 2}))
	for name, op := range map[string]func() (Tensor, error){
		"Add":                          func() (Tensor, error) { return Add(a, b) },
		"Sqrt":                         func() (Tensor, error) { return Sqrt(a) },
		"Gt":                           func() (Tensor, error) { return Gt(a, b) },
		"MatMul":                       func() (Tensor, error) { return MatMul(a, dense(Float32, 5, 3)) },
		"MatVecMul":                    func() (Tensor, error) { return MatVecMul(a, vector) },
		"Outer":                        func() (Tensor, error) { return Outer(vector, vector) },
		"Dot of vectors":               func() (Tensor, error) { return Dot(vector, vector) },
		"Dot of a vector and a matrix": func() (Tensor, error) { return Dot(vector, unlimited) },
		"Dot of a matrix and a vector": func() (Tensor, error) { return Dot(a, New(WithBacking(Random(Float32, 5)))) },
		"Dot of matrices":              func() (Tensor, error) { return Dot(a, unlimited) },
		"Dot of a scalar and a matrix": func() (Tensor, error) { return Dot(scalar, unlimited) },
		"Dot of a matrix and a scalar": func() (Tensor, error) { return Dot(a, New(FromScalar(float32(2)))) },
		"Dot of scalars":               func() (Tensor, error) { return Dot(scalar, New(FromScalar(float32(2)))) },
		"Dot with 3 dimensions":        func() (Tensor, error) { return Dot(dense(Float32, 2, 3, 5), unlimited) },
		"Contract":                     func() (Tensor, error) { return Contract(a, b, []int{1}, []int{1}) },
		"Transpose":                    func() (Tensor, error) { return Transpose(a, 1, 0) },
		"Concat":                       func() (Tensor, error) { return Concat(0, a, b) },
		"Stack":                        func() (Tensor, error) { return Stack(0, a, b) },
		"Repeat":                       func() (Tensor, error) { return Repeat(a, 0, 2) },
		"ByIndices":                    func() (Tensor, error) { return ByIndices(a, indices, 0) },
		"ByIndicesB":                   func() (Tensor, error) { return ByIndicesB(a, dense(Float32, 2, 5), indices, 0) },
		"SoftMax":                      func() (Tensor, error) { return SoftMax(a, 1) },
		"SoftMax, columns": func() (Tensor, error) {
			return SoftMax(New(WithShape(4, 5), AsFortran(Random(Float32, 20)), WithEngine(e)), 1)
		},
		"LogSoftMaxB":    func() (Tensor, error) { return LogSoftMaxB(a, b, 1) },
		"Sum of an axis": func() (Tensor, error) { return Sum(a, 0) },
		"Sum":            func() (Tensor, error) { return Sum(a) },
		"Argmax":         func() (Tensor, error) { return Argmax(a, 0) },
		"Argmin":         func() (Tensor, error) { return Argmin(a, 1) },
		"Argmin of all":  func() (Tensor, error) { return Argmin(a, AllAxes) },
		"SVD s":          func() (Tensor, error) { s, _, _, err := square.SVD(true, true); return s, err },
		"SVD u":          func() (Tensor, error) { _, u, _, err := square.SVD(true, true); return u, err },
		"SVD v":          func() (Tensor, error) { _, _, v, err := square.SVD(true, true); return v, err },
	} {
		got, err := op()
		if err != nil {
			t.Errorf("%v: %v", name, err)
			continue
		}
		if got.Engine() != Engine(e) {
			t.Errorf("%v: the engine of the result is %#v", name, got.Engine())
		}
	}
}

func TestFloatEngines_WithMaxProcs(t *testing.T) {
	require.Equal(t, Float32Engine{StdEng{maxProcs: 2}}, Float32Engine{}.WithMaxProcs(2))
	require.Equal(t, Float64Engine{StdEng{maxProcs: 2}}, Float64Engine{}.WithMaxProcs(2))
	require.Equal(t, StdEng{}, StdEng{}.WithMaxProcs(-1))
}

// Gonum uses its own BLAS for SVD.
func TestLimitBLAS_svd(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(8))
	runtime.GC() // starts goroutines of its own when it runs for the first time after that
	x := New(WithShape(300, 300), WithBacking(Random(Float64, 300*300)))
	svd := func(b BLAS) (values interface{}, started int) {
		defer blas64.Use(blas64.Implementation())
		blas64.Use(b)
		started, _ = goroutinesOf(func() {
			s, _, _, err := x.SVD(true, true)
			require.NoError(t, err)
			values = s.Data()
		})
		return values, started
	}
	want, _ := svd(gonum.Implementation{})
	got, started := svd(LimitBLAS(gonum.Implementation{}, 1))
	require.Equal(t, want, got)
	require.Zero(t, started)
}

// The limit does not change the results, also if BLAS adds to c or has transposed matrices.
func TestLimitBLAS(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(8))
	runtime.GC() // starts goroutines of its own when it runs for the first time after that
	const lda, ldb, ldc = 420, 430, 440
	a, b, c := Random(Float32, 420*lda).([]float32), Random(Float32, 430*ldb).([]float32), Random(Float32, 420*ldc).([]float32)
	ad, bd, cd := Random(Float64, 420*lda).([]float64), Random(Float64, 430*ldb).([]float64), Random(Float64, 420*ldc).([]float64)
	// These are in the first block of Gonum, because the ones in others can be missing from the result if alpha is 0
	a[30*lda+20], ad[30*lda+20], b[10*ldb+40], bd[10*ldb+40] = float32(math.NaN()), math.NaN(), float32(math.Inf(1)), math.Inf(1)
	implementations := []BLAS{gonum.Implementation{}, gemm.Implementation{}}
	if b := WhichBLAS(); b != implementations[0] && b != implementations[1] {
		implementations = append(implementations, b)
	}
	for _, bl := range implementations {
		for _, size := range [][3]int{{1, 1, 1}, {64, 192, 70}, {65, 192, 70}, {64, 193, 70}, {200, 400, 65}, {401, 30, 129}, {7, 410, 200}, {300, 300, 1}} {
			m, n, k := size[0], size[1], size[2]
			for _, trans := range [][2]blas.Transpose{{blas.NoTrans, blas.NoTrans}, {blas.Trans, blas.NoTrans}, {blas.NoTrans, blas.Trans}, {blas.Trans, blas.Trans}} {
				for _, f := range [][2]float64{{1, 0}, {1, 1}, {0.5, 2}, {0, 0}} {
					want, wantD := append([]float32(nil), c...), append([]float64(nil), cd...)
					bl.Sgemm(trans[0], trans[1], m, n, k, float32(f[0]), a, lda, b, ldb, float32(f[1]), want, ldc)
					bl.Dgemm(trans[0], trans[1], m, n, k, f[0], ad, lda, bd, ldb, f[1], wantD, ldc)
					for _, procs := range []int{0, 1, 3, 20} {
						got, gotD := append([]float32(nil), c...), append([]float64(nil), cd...)
						limited := LimitBLAS(bl, procs)
						started, _ := goroutinesOf(func() {
							limited.Sgemm(trans[0], trans[1], m, n, k, float32(f[0]), a, lda, b, ldb, float32(f[1]), got, ldc)
							limited.Dgemm(trans[0], trans[1], m, n, k, f[0], ad, lda, bd, ldb, f[1], gotD, ldc)
						})
						if procs == 1 && started > 0 {
							t.Errorf("%T: %v %v: %d goroutines with a limit of 1", bl, size, trans, started)
						}
						// each of the two products can start 7 goroutines to copy a matrix, and 7 to multiply
						if procs == 20 && started > 2*2*7 {
							t.Errorf("%T: %v %v: %d goroutines with a limit that is higher than GOMAXPROCS", bl, size, trans, started)
						}
						for i := range want {
							if !same(want[i], got[i]) || !same(wantD[i], gotD[i]) {
								t.Fatalf("%T: %v %v %v, %d processors: element %d is %v and %v instead of %v and %v", bl, size, trans, f, procs, i, got[i], gotD[i], want[i], wantD[i])
							}
						}
					}
				}
			}
		}
	}
}

// same returns true if x and y are equal or both NaN.
func same[T float32 | float64](x, y T) bool { return x == y || x != x && y != y }

func TestLimitBLAS_invalid(t *testing.T) {
	x := make([]float32, 100*100)
	require.Panics(t, func() {
		LimitBLAS(gonum.Implementation{}, 2).Sgemm(blas.NoTrans, blas.NoTrans, 100, 300, 100, 1, x, 100, x, 300, 0, x, 300)
	})
}

// The BLAS of all engines can have a limit, which one of them can only lower.
func TestLimitBLAS_use(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(8))
	runtime.GC()
	defer Use(WhichBLAS())
	for _, b := range []BLAS{WhichBLAS(), gonum.Implementation{}} {
		for _, limits := range [][3]int{{1, 0, 1}, {1, 4, 1}, {4, 1, 1}, {0, 1, 1}, {0, 0, 0}} {
			Use(LimitBLAS(b, limits[0]))
			x := New(WithShape(400, 400), WithBacking(Random(Float32, 400*400)), WithEngine(StdEng{}.WithMaxProcs(limits[1])))
			started, ok := goroutinesOf(func() {
				_, err := MatMul(x, x)
				require.NoError(t, err)
			})
			if want := limits[2]; ok && (started == 0) != (want == 1) {
				t.Errorf("%T: %d goroutines with a limit of %d for BLAS and of %d for the engine", b, started, limits[0], limits[1])
			}
		}
	}
}

// The number of the first element of a part has to fit into 32 bits, also while it is calculated.
func TestLimitBLAS_wide(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4))
	const n = 5_200_001
	b, c := make([]float32, n), make([]float32, n)
	for i := range b {
		b[i] = float32(i)
	}
	LimitBLAS(gonum.Implementation{}, 2).Sgemm(blas.NoTrans, blas.NoTrans, 1, n, 1, 2, []float32{1}, 1, b, n, 0, c, n)
	for i := range c {
		if c[i] != 2*b[i] {
			t.Fatalf("element %d is %v instead of %v", i, c[i], 2*b[i])
		}
	}
}
