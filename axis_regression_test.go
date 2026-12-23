package tensor

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestSoftMax_lastDimUsesOwnRow(t *testing.T) {
	rows32, rows64 := []float32{1000, 0, 0, 0, 0, 1000, 1000, 0}, []float64{1000, 0, 0, 0, 0, 1000, 1000, 0}
	r32, err := SoftMax(New(WithShape(4, 2), WithBacking(rows32)), 1)
	if err != nil {
		t.Fatal(err)
	}
	assert.Equal(t, []float32{1, 0, 0.5, 0.5, 0, 1, 1, 0}, r32.Data())

	r64, err := SoftMax(New(WithShape(4, 2), WithBacking(rows64)), 1)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float64{1, 0, 0.5, 0.5, 0, 1, 1, 0} {
		assert.InDelta(t, want, r64.Data().([]float64)[i], 1e-12)
	}
}

func TestReduce_innerAxis4D(t *testing.T) {
	shape := Shape{2, 3, 4, 2}
	T := New(WithShape(shape...), WithBacking(Range(Float64, 0, shape.TotalSize())))
	data := T.Float64s()
	for axis := range shape {
		stride := T.Strides()[axis]
		var sums, maxes []float64
		for i := range data {
			if (i/stride)%shape[axis] != 0 {
				continue
			}
			var sum float64
			for k := 0; k < shape[axis]; k++ {
				sum += data[i+k*stride]
			}
			sums = append(sums, sum)
			maxes = append(maxes, data[i+(shape[axis]-1)*stride])
		}

		sum, err := Sum(T, axis)
		if err != nil {
			t.Fatal(err)
		}
		assert.Equal(t, sums, sum.Data(), "Sum axis %d", axis)

		max, err := T.Max(axis)
		if err != nil {
			t.Fatal(err)
		}
		assert.Equal(t, maxes, max.Data(), "Max axis %d", axis)
	}
}

func TestArgmethods_maskedAxis(t *testing.T) {
	T := New(WithShape(2, 3), WithBacking([]float64{1, 2, 3, 1, 2, 3}, []bool{false, false, true, true, false, false}))
	max, err := Argmax(T, 1)
	if err != nil {
		t.Fatal(err)
	}
	assert.Equal(t, []int{1, 2}, max.Data())

	min, err := Argmin(T, 1)
	if err != nil {
		t.Fatal(err)
	}
	assert.Equal(t, []int{0, 1}, min.Data())
}
