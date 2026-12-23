package tensor

import (
	"testing"

	"gonum.org/v1/gonum/mat"
)

// matrixLayouts returns matrices with the same elements in different places of their memory.
func matrixLayouts(t *testing.T, dt Dtype, rows, cols int) map[string]*Dense {
	transposed := New(WithShape(cols, rows), Of(dt))
	if err := transposed.T(); err != nil {
		t.Fatal(err)
	}
	larger := New(WithShape(rows+2, cols+2), WithBacking(Range(dt, 0, (rows+2)*(cols+2))))
	view, err := larger.Slice(makeRS(1, 1+rows), makeRS(1, 1+cols))
	if err != nil {
		t.Fatal(err)
	}
	retVal := map[string]*Dense{
		"row major":     New(WithShape(rows, cols), Of(dt)),
		"col major":     New(WithShape(rows, cols), Of(dt), AsFortran(nil)),
		"transposed":    transposed,
		"view":          view.(*Dense),
		"clone of view": view.Clone().(*Dense),
	}
	values := New(WithShape(rows*cols), WithBacking(Range(dt, 1, 1+rows*cols)))
	for _, T := range retVal {
		for i := 0; i < rows*cols; i++ {
			if err := T.SetAt(values.Get(i), i/cols, i%cols); err != nil {
				t.Fatal(err)
			}
		}
	}
	return retVal
}

func TestDense_Eq_layouts(t *testing.T) {
	for _, dt := range []Dtype{Float64, Int32} {
		as, bs := matrixLayouts(t, dt, 3, 3), matrixLayouts(t, dt, 3, 3)
		for nameA, a := range as {
			for nameB, b := range bs {
				if !a.Eq(b) {
					t.Errorf("%v: expected %v and %v to be equal", dt, nameA, nameB)
				}
				old, err := b.At(1, 2)
				if err != nil {
					t.Fatal(err)
				}
				other, _ := b.At(0, 0)
				if err = b.SetAt(other, 1, 2); err != nil {
					t.Fatal(err)
				}
				if a.Eq(b) {
					t.Errorf("%v: expected %v and a changed %v to be different", dt, nameA, nameB)
				}
				if err = b.SetAt(old, 1, 2); err != nil {
					t.Fatal(err)
				}
			}
		}
	}

	// they share all the memory, but the elements are at other coordinates
	a := New(WithShape(2, 2), WithBacking([]float64{1, 2, 3, 4}))
	b := a.ShallowClone()
	if err := b.T(); err != nil {
		t.Fatal(err)
	}
	if a.Eq(b) {
		t.Error("expected a matrix and its transpose to be different")
	}
}

func TestToMat64_layouts(t *testing.T) {
	for _, dt := range []Dtype{Float64, Int32} {
		for name, T := range matrixLayouts(t, dt, 3, 4) {
			for _, opts := range [][]FuncOpt{nil, {UseUnsafe()}} {
				m, err := ToMat64(T, opts...)
				if err != nil {
					t.Errorf("%v %v: %v", name, dt, err)
					continue
				}
				if r, c := m.Dims(); r != 3 || c != 4 {
					t.Fatalf("%v %v: unexpected dimensions %d, %d", name, dt, r, c)
				}
				for i := 0; i < 12; i++ {
					if x := m.At(i/4, i%4); x != float64(i+1) {
						t.Errorf("%v %v: want %d at (%d, %d), got %v", name, dt, i+1, i/4, i%4, x)
						break
					}
				}
			}
		}
	}
}

func TestFromMat64_slice(t *testing.T) {
	larger := mat.NewDense(3, 4, Range(Float64, 0, 12).([]float64))
	m := larger.Slice(0, 2, 1, 3).(*mat.Dense)
	want := New(WithShape(2, 2), WithBacking([]float64{1, 2, 5, 6}))
	for _, opts := range [][]FuncOpt{nil, {UseUnsafe()}} {
		if got := FromMat64(m, opts...); !want.Eq(got) {
			t.Errorf("want %v, got %v", want.Data(), got.Data())
		}
	}
	if got := FromMat64(m, As(Float32)); !got.Eq(New(WithShape(2, 2), WithBacking([]float32{1, 2, 5, 6}))) {
		t.Errorf("unexpected float32 values: %v", got.Data())
	}
}

func TestDense_SVD_colMajor(t *testing.T) {
	layouts := matrixLayouts(t, Float64, 3, 4)
	want, _, _, err := layouts["row major"].SVD(true, false)
	if err != nil {
		t.Fatal(err)
	}
	for name, T := range layouts {
		s, u, v, err := T.SVD(true, false)
		if err != nil {
			t.Errorf("%v: %v", name, err)
			continue
		}
		if !allClose(s.Data(), want.Data()) {
			t.Errorf("%v: want %v, got %v", name, want.Data(), s.Data())
		}
		// T = u × diag(s) × vᵀ
		for i := 0; i < 12; i++ {
			var x float64
			for k := 0; k < 3; k++ {
				ux, _ := u.At(i/4, k)
				vx, _ := v.At(i%4, k)
				x += ux.(float64) * s.Float64s()[k] * vx.(float64)
			}
			if diff := x - float64(i+1); diff > 1e-9 || diff < -1e-9 {
				t.Errorf("%v: want %d at (%d, %d), got %v", name, i+1, i/4, i%4, x)
				break
			}
		}
	}
}

// With UseUnsafe, memory is only shared if the elements are stored in the same way.
func TestMat64_sharedMemory(t *testing.T) {
	rowMajor := New(WithShape(2, 3), WithBacking(Range(Float64, 0, 6)))
	m, err := ToMat64(rowMajor, UseUnsafe())
	if err != nil {
		t.Fatal(err)
	}
	m.Set(0, 1, 100)
	if x, _ := rowMajor.At(0, 1); x != 100.0 {
		t.Errorf("ToMat64 did not share the memory of a row-major tensor: got %v", x)
	}

	colMajor := New(WithShape(2, 3), Of(Float64), AsFortran(nil))
	if m, err = ToMat64(colMajor, UseUnsafe()); err != nil {
		t.Fatal(err)
	}
	m.Set(0, 1, 100)
	if x, _ := colMajor.At(0, 1); x != 0.0 {
		t.Errorf("ToMat64 shared the memory of a column-major tensor: got %v", x)
	}

	contiguous := mat.NewDense(2, 3, []float64{0, 1, 2, 3, 4, 5})
	T := FromMat64(contiguous, UseUnsafe())
	contiguous.Set(1, 2, 100)
	if x, _ := T.At(1, 2); x != 100.0 {
		t.Errorf("FromMat64 did not share the memory of a contiguous matrix: got %v", x)
	}
}
