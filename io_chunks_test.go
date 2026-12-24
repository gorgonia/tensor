package tensor

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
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
