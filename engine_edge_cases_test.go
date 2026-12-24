package tensor

import (
	"fmt"
	"sync"
	"testing"
	"time"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor/internal/storage"
)

// The engines for one type give the same results as StdEng, also if the operands have other layouts or share memory.
func TestFMA_engines(t *testing.T) {
	type operands func(mk func(shape ...int) *Dense) (a, x, y *Dense)
	view := func(x *Dense, slices ...Slice) *Dense {
		v, err := x.Slice(slices...)
		require.NoError(t, err)
		return v.(*Dense)
	}
	transposed := func(x *Dense) *Dense {
		require.NoError(t, x.T())
		return x
	}
	masked := func(x *Dense) *Dense {
		x.ResetMask(false)
		require.NoError(t, x.SetMaskAt(true, 0, 1))
		return x
	}
	cases := map[string]operands{
		"plain":        func(mk func(...int) *Dense) (a, x, y *Dense) { return mk(2, 3), mk(2, 3), mk(2, 3) },
		"transposed x": func(mk func(...int) *Dense) (a, x, y *Dense) { return mk(2, 3), transposed(mk(3, 2)), mk(2, 3) },
		"transposed y": func(mk func(...int) *Dense) (a, x, y *Dense) { return mk(2, 3), mk(2, 3), transposed(mk(3, 2)) },
		"views": func(mk func(...int) *Dense) (a, x, y *Dense) {
			return view(mk(3, 4), makeRS(0, 2), makeRS(0, 3)), mk(2, 3), view(mk(3, 4), makeRS(1, 3), makeRS(1, 4))
		},
		"masked": func(mk func(...int) *Dense) (a, x, y *Dense) { return masked(mk(2, 3)), mk(2, 3), mk(2, 3) },
		"same": func(mk func(...int) *Dense) (a, x, y *Dense) {
			y = mk(3, 3)
			return y, y, y
		},
		"overlapping": func(mk func(...int) *Dense) (a, x, y *Dense) {
			all := mk(4, 3)
			a = view(all, makeRS(0, 2))
			return a, a, view(all, makeRS(1, 3))
		},
		"transposed itself": func(mk func(...int) *Dense) (a, x, y *Dense) {
			y = mk(3, 3)
			x = transposed(y.ShallowClone())
			return x, x, y
		},
		"smaller x": func(mk func(...int) *Dense) (a, x, y *Dense) { return mk(2, 3), mk(2, 2), mk(2, 3) },
		"smaller y": func(mk func(...int) *Dense) (a, x, y *Dense) { return mk(2, 3), mk(2, 3), mk(2, 2) },
		"larger y":  func(mk func(...int) *Dense) (a, x, y *Dense) { return mk(2, 3), mk(2, 3), mk(3, 3) },
		"larger x":  func(mk func(...int) *Dense) (a, x, y *Dense) { return mk(2, 3), mk(3, 3), mk(2, 3) },
	}
	invalid := map[string]bool{"smaller x": true, "smaller y": true, "larger y": true, "larger x": true}

	for _, special := range []struct {
		dt     Dtype
		engine Engine
		two    interface{}
	}{{Float64, Float64Engine{}, 2.0}, {Float32, Float32Engine{}, float32(2)}} {
		for name, operands := range cases {
			for _, scalar := range []bool{false, true} {
				wantInvalid := invalid[name]
				if scalar { // x is not used
					wantInvalid = name == "smaller y" || name == "larger y"
				}
				name := fmt.Sprintf("%v %s, scalar: %v", special.dt, name, scalar)
				run := func(e Engine) (string, error) {
					a, x, y := operands(func(shape ...int) *Dense {
						return New(WithShape(shape...), WithBacking(Range(special.dt, 1, 1+ProdInts(shape))), WithEngine(e))
					})
					var by interface{} = x
					if scalar {
						by = special.two
					}
					got, err := FMA(a, by, y)
					if err != nil {
						return "", err
					}
					assert.True(t, got == Tensor(y), "%s: the result is not in y", name)
					return fmt.Sprintf("%v %v %v", y.Shape(), y.Materialize().Data(), y.Mask()), nil
				}
				want, wantErr := run(StdEng{})
				got, err := run(special.engine)
				assert.Equal(t, wantErr != nil, err != nil, "%s: %v and %v", name, wantErr, err)
				assert.Equal(t, want, got, name)
				assert.Equal(t, wantInvalid, err != nil, name)
			}
		}
	}

	two := 2.0
	y, err := FMA(New(WithBacking([]float64{1, 2}), WithEngine(Float64Engine{})), &two, New(WithBacking([]float64{3, 4})))
	require.NoError(t, err)
	assert.Equal(t, []float64{5, 8}, y.Data())
}

func TestNewCS_shapes(t *testing.T) {
	indices, indptr := []int{0, 3, 2, 0}, []int{0, 2, 3, 4}
	data := []float64{1, 2, 3, 4}

	csr := NewCSR(indices, indptr, data)
	assert.Equal(t, Shape{3, 4}, csr.Shape())
	assert.Equal(t, []float64{1, 0, 0, 2, 0, 0, 3, 0, 4, 0, 0, 0}, csr.Dense().Data())
	assert.Equal(t, indices, csr.Indices())
	assert.Equal(t, indptr, csr.Indptr())

	csc := NewCSC(indices, indptr, data)
	assert.Equal(t, Shape{4, 3}, csc.Shape())
	dense := csc.Dense()
	require.NoError(t, dense.T())
	assert.True(t, csr.Dense().Eq(dense))

	empty := NewCSR(nil, nil, []float64{})
	assert.Equal(t, Shape{0, 0}, empty.Shape())
	assert.Equal(t, []int{0}, empty.Indptr())
	assert.Equal(t, 0, empty.Dense().Size())
	for _, shape := range []Shape{{0, 0}, {0, 3}, {3, 0}, {2, 3}} {
		for _, empty := range []*CS{
			NewCSR(nil, nil, []float64{}, WithShape(shape...)),
			NewCSC(nil, nil, []float64{}, WithShape(shape...)),
		} {
			assert.Equal(t, shape, empty.Shape())
			assert.True(t, New(Of(Float64), WithShape(shape...)).Eq(empty.Dense()), "%v", shape)
		}
	}
	assert.Panics(t, func() { NewCSR(nil, nil, []float64{}, WithShape(-1, 3)) })

	assert.Equal(t, Shape{3, 6}, NewCSR(indices, indptr, data, WithShape(3, 6)).Shape())
	assert.Equal(t, Shape{6, 3}, NewCSC(indices, indptr, data, WithShape(6, 3)).Shape())
	for name, f := range map[string]func(){
		"few rows":         func() { NewCSR(indices, indptr, data, WithShape(2, 4)) },
		"many rows":        func() { NewCSR(indices, indptr, data, WithShape(4, 4)) },
		"few columns":      func() { NewCSR(indices, indptr, data, WithShape(3, 3)) },
		"rows of CSC":      func() { NewCSC(indices, indptr, data, WithShape(3, 4)) },
		"negative index":   func() { NewCSR([]int{0, -1, 2, 0}, indptr, data) },
		"few indices":      func() { NewCSR(indices[:3], indptr, data) },
		"unsorted pointer": func() { NewCSR(indices, []int{0, 3, 2, 4}, data) },
		"no pointers":      func() { NewCSR(indices, nil, data) },
	} {
		assert.Panics(t, f, name)
	}
}

func TestFromMemory_clone(t *testing.T) {
	backing := []float64{1, 2, 3, 4}
	x := New(Of(Float64), WithShape(2, 2), FromMemory(uintptr(unsafe.Pointer(&backing[0])), 32))
	assert.True(t, x.IsManuallyManaged())
	view, err := x.Slice(ss(1))
	require.NoError(t, err)
	assert.True(t, view.IsManuallyManaged())

	// Go manages the memory of copies and results
	y := x.Clone().(*Dense)
	assert.False(t, y.IsManuallyManaged())
	sum, err := Add(x, x)
	require.NoError(t, err)
	assert.False(t, sum.IsManuallyManaged())
	require.NoError(t, y.Memset(0.0))
	assert.Equal(t, []float64{1, 2, 3, 4}, backing)
}

func TestDense_Eq_nil(t *testing.T) {
	var none *Dense
	x := New(WithBacking([]float64{1, 2}))
	assert.False(t, x.Eq(none))
	assert.False(t, none.Eq(x))
	assert.False(t, x.Eq(nil))
	assert.True(t, none.Eq(none))
}

func TestI_bool(t *testing.T) {
	assert.Equal(t, []bool{false, true, false, false, false, true}, I(Bool, 2, 3, 1).Data())
}

// Goroutines that return something to a full pool at the same time don't wait for each other.
// They seldom did, so this is mostly useful with the race detector.
func TestPools_full(t *testing.T) {
	done := make(chan struct{})
	go func() {
		defer close(done)
		var wg sync.WaitGroup
		for i := 0; i < 8; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for j := 0; j < PoolSize; j++ {
					ReturnTensor(new(Dense))
					returnHeader(borrowHeader())
					returnHeader(new(storage.Header))
					ReturnBools(make([]bool, pooledBools))
					if j%100 == 0 {
						UsePool()
						borrowDense()
						borrowHeader()
						BorrowBools(1)
					}
				}
			}()
		}
		wg.Wait()
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Minute):
		t.Fatal("a goroutine waits for a place in a pool")
	}
}

func TestBorrowBools(t *testing.T) {
	for size := 0; size <= 2*pooledBools; size++ {
		is := BorrowBools(size)
		assert.Equal(t, make([]bool, size), is)
		for i := range is {
			is[i] = true
		}
		ReturnBools(is)
		ReturnBools(make([]bool, size)) // it can be shorter than the ones that are borrowed later
	}
}

func TestStdEng_Memcpy(t *testing.T) {
	dst, src := New(WithShape(3), Of(Int)), New(WithBacking([]int{4, 5}))
	assert.NoError(t, StdEng{}.Memcpy(dst, src))
	assert.NoError(t, StdEng{}.Memcpy(dst.arrPtr(), src.arrPtr()))
	assert.Equal(t, []int{4, 5, 0}, dst.Data())
	assert.Error(t, StdEng{}.Memcpy(dst, New(WithBacking([]float64{1, 2}))), "other type")
	assert.Error(t, StdEng{}.Memcpy(dst, nil))
	assert.Equal(t, []int{4, 5, 0}, dst.Data())
}
