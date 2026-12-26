package tensor

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"reflect"
	"testing"
	"testing/iotest"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The elements are written and read in chunks, and these tensors need more than one.
func TestNpy_chunks(t *testing.T) {
	for _, dt := range []Dtype{Bool, Int, Uint, Int8, Uint16, Float32, Float64, Complex128} {
		size := ioChunk/int(dt.Size()) + 3
		x := New(Of(dt), WithShape(size, 2))
		raw := x.hdr().Raw
		for i := range raw {
			raw[i] = byte(i*7) & 1
		}
		var buf bytes.Buffer
		if err := x.WriteNpy(&buf); err != nil {
			t.Fatalf("%v: %v", dt, err)
		}
		saved := buf.Bytes()
		got := new(Dense)
		if err := got.ReadNpy(bytes.NewReader(saved)); err != nil {
			t.Fatalf("%v: %v", dt, err)
		}
		if !got.Shape().Eq(x.Shape()) || !bytes.Equal(got.hdr().Raw, raw) {
			t.Errorf("%v: the elements changed", dt)
		}
		if err := new(Dense).ReadNpy(bytes.NewReader(saved[:len(saved)-1])); err == nil {
			t.Errorf("%v: want an error for a file without its last byte", dt)
		}
	}
}

func TestReadNpy_bigEndian(t *testing.T) {
	want := Range(Float64, 0, ioChunk/8+5).([]float64)
	header := fmt.Sprintf("{'descr': '>f8', 'fortran_order': False, 'shape': (%d,), }\n", len(want))
	buf := bytes.NewBufferString("\x93NUMPY\x01\x00")
	binary.Write(buf, binary.LittleEndian, uint16(len(header)))
	buf.WriteString(header)
	binary.Write(buf, binary.BigEndian, want)

	got := new(Dense)
	if err := got.ReadNpy(buf); err != nil {
		t.Fatal(err)
	}
	assert.Equal(t, want, got.Data())
}

// Long runs of elements are reduced in another way than short ones.
func TestReduce_runs(t *testing.T) {
	const outer, size = 3, 5
	for _, inner := range []int{1, minReducedRun - 1, minReducedRun, minReducedRun + 1} {
		x := New(WithShape(outer, size, inner), WithBacking(Range(Float64, 0, outer*size*inner)))
		data := x.Data().([]float64)
		var sums, largest []float64
		for i := 0; i < outer; i++ {
			for k := 0; k < inner; k++ {
				var sum, max float64
				for j := 0; j < size; j++ {
					v := data[(i*size+j)*inner+k]
					sum += v
					if v > max {
						max = v
					}
				}
				sums, largest = append(sums, sum), append(largest, max)
			}
		}
		sum, err := x.Sum(1)
		if err != nil {
			t.Fatal(err)
		}
		max, err := x.Max(1)
		if err != nil {
			t.Fatal(err)
		}
		reduced, err := x.Reduce(func(a, b float64) float64 { return a + b }, 1, 0.0)
		if err != nil {
			t.Fatal(err)
		}
		for name, got := range map[string]*Dense{"Sum": sum, "Max": max, "Reduce": reduced} {
			want := sums
			if name == "Max" {
				want = largest
			}
			assert.Equal(t, want, got.Data(), "%s of runs of %d elements", name, inner)
			assert.True(t, got.Shape().Eq(Shape{outer, inner}), "%s has the shape %v", name, got.Shape())
		}
	}
}

// Elements that are not in row major order, or that are masked, are copied before they are written.
func TestNpy_chunksOfLayouts(t *testing.T) {
	const rows, cols = ioChunk/8/4 + 3, 5
	value := func(i, j int) float64 { return float64(i*cols + j) }
	for name, x := range layoutsOf(t, StdEng{}, rows, cols, value) {
		for _, masked := range []bool{false, true} {
			if masked {
				x.ResetMask(false)
				for i := 0; i < rows; i += 7 {
					if err := x.SetMaskAt(true, i, i%cols); err != nil {
						t.Fatal(err)
					}
				}
			}
			var buf bytes.Buffer
			if err := x.WriteNpy(&buf); err != nil {
				t.Fatal(err)
			}
			got := new(Dense)
			// the reader returns one byte at a time
			if err := got.ReadNpy(iotest.OneByteReader(&buf)); err != nil {
				t.Fatal(err)
			}
			data := got.Data().([]float64)
			for i := 0; i < rows; i++ {
				for j := 0; j < cols; j++ {
					want := value(i, j)
					if masked && i%7 == 0 && j == i%cols {
						want = x.FillValue().(float64)
					}
					if data[i*cols+j] != want {
						t.Fatalf("%s, masked: %v: element (%d, %d) is %v, want %v", name, masked, i, j, data[i*cols+j], want)
					}
				}
			}
		}
	}
}

func TestReadNpy_readerError(t *testing.T) {
	var buf bytes.Buffer
	if err := New(Of(Float64), WithShape(ioChunk/4)).WriteNpy(&buf); err != nil {
		t.Fatal(err)
	}
	broken := errors.New("broken")
	saved := buf.Bytes()
	r := io.MultiReader(bytes.NewReader(saved[:len(saved)-ioChunk/2]), iotest.ErrReader(broken))
	x := New(WithBacking([]float64{1, 2}))
	assert.ErrorIs(t, x.ReadNpy(r), broken)
	assert.Equal(t, []float64{1, 2}, x.Data())
}

// Every function is only used for its own axes, however long the runs of elements are.
func TestOptimizedReduce_functions(t *testing.T) {
	last := func(a, b int) int { return a + 100*b }
	between := func(a, b int) int { return a + 10*b }
	first := func(a, b int) int { return a + b }
	for _, inner := range []int{1, minReducedRun - 1, minReducedRun, 3 * minReducedRun} {
		x := New(Of(Int), WithShape(2, 3, inner))
		x.Memset(1)
		for axis, want := range []int{2, 1 + 2*10, 100 * inner} {
			got, err := StdEng{}.OptimizedReduce(x, axis, first, last, between, 0)
			if err != nil {
				t.Fatal(err)
			}
			for _, v := range got.Data().([]int) {
				if v != want {
					t.Fatalf("axis %d with runs of %d elements: got %d, want %d", axis, inner, v, want)
				}
			}
		}
	}
}

func TestSum_runTypes(t *testing.T) {
	for _, dt := range []Dtype{Int8, Uint16, Int32, Float32, Complex64, Complex128} {
		x := New(Of(dt), WithShape(2, 3, 4*minReducedRun))
		one := reflect.ValueOf(1)
		if dt == Complex64 || dt == Complex128 {
			one = reflect.ValueOf(complex(1, 0))
		}
		x.Memset(one.Convert(dt.Type).Interface())
		want := New(Of(dt), WithShape(2, 4*minReducedRun))
		three := reflect.ValueOf(3)
		if dt == Complex64 || dt == Complex128 {
			three = reflect.ValueOf(complex(3, 0))
		}
		want.Memset(three.Convert(dt.Type).Interface())
		got, err := x.Sum(1)
		if err != nil {
			t.Fatal(err)
		}
		assert.Equal(t, want.Data(), got.Data(), "%v", dt)
	}
}

// The runs of a middle axis are long enough to be reduced together, except where elements are masked.
func TestReduce_maskedRuns(t *testing.T) {
	const layers, rows, cols = 3, 4, 20
	x := New(WithShape(layers, rows, cols), WithBacking(Range(Float64, 1, layers*rows*cols+1)))
	x.ResetMask(false)
	masked := func(i, j, k int) bool { return (i+2*j+3*k)%5 == 0 }
	want := make([]float64, layers*cols)
	for i := 0; i < layers; i++ {
		for j := 0; j < rows; j++ {
			for k := 0; k < cols; k++ {
				if masked(i, j, k) {
					require.NoError(t, x.SetMaskAt(true, i, j, k))
					continue
				}
				want[i*cols+k] += float64((i*rows+j)*cols + k + 1)
			}
		}
	}
	got, err := x.Sum(1)
	require.NoError(t, err)
	assert.Equal(t, Shape{layers, cols}, got.Shape())
	assert.Equal(t, want, got.Data())
}
