package tensor

import (
	"bytes"
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Single elements are repeated with a loop for each size, or one by one if there is no loop for the type.
func TestRepeat_elements(t *testing.T) {
	type three [3]uint32
	type pair [2]uint64
	type named string
	data := []interface{}{
		[]float64{1, math.Copysign(0, -1), 3, 4, math.Inf(1), 6},
		[]float32{1, 2, 3, 4, 5, 6},
		[]int16{1, -2, 3, 4, 5, 6},
		[]uint8{1, 2, 3, 4, 5, 6},
		[]bool{true, false, false, true, true, false},
		[]complex128{1, 2i, 3, 4, 5, 6},
		[]string{"a", "", "c", "d", "e", "f"},
		[]named{"a", "", "c", "d", "e", "f"},
		[]three{{1, 2, 3}, {4}, {5}, {6}, {7}, {8}},
		[]pair{{1, 2}, {4}, {5}, {6}, {7}, {8}},
		[]*int{new(int), nil, new(int), new(int), nil, new(int)},
	}
	for _, x := range data {
		typ := reflect.TypeOf(x).Elem()
		for _, colMajor := range []bool{false, true} {
			opts := []ConsOpt{WithShape(3, 2), WithBacking(x)}
			if colMajor {
				opts = []ConsOpt{WithShape(3, 2), AsFortran(x)}
			}
			T := New(opts...)
			for _, repeats := range [][]int{{1}, {2}, {5}, {0, 3}, {2, 0}, {0}} {
				msg := fmt.Sprintf("%v, col major: %v, %v", typ, colMajor, repeats)
				var each []int
				for i := 0; i < 2; i++ {
					each = append(each, repeats[i%len(repeats)])
				}
				cols := each[0] + each[1]
				var want []interface{}
				for row := 0; row < 3; row++ {
					for col, n := range each {
						v, err := T.At(row, col)
						require.NoError(t, err)
						for ; n > 0; n-- {
							want = append(want, v)
						}
					}
				}

				got, err := Repeat(T, 1, repeats...)
				require.NoError(t, err, msg)
				require.Equal(t, Shape{3, cols}, got.Shape(), msg)
				for i, w := range want {
					v, err := got.At(i/cols, i%cols)
					require.NoError(t, err)
					assert.Equal(t, w, v, msg)
				}
			}
		}
	}
}

// Numbers are written without a csv.Writer. The files are the same as with one.
func TestDense_WriteCSV_numbers(t *testing.T) {
	data := []interface{}{
		[]float64{0, math.Copysign(0, -1), 1.0 / 3, 1e20, 1e21, -1e22, 123456789, 1e-4, 1e-5, math.NaN(), math.Inf(1), math.Inf(-1),
			math.MaxFloat64, math.SmallestNonzeroFloat64, 100000, 2097152},
		[]float32{0, 0.1, 1.0 / 3, 1e20, 1e21, 16777216, 123456789, 1e-4, 1e-5, float32(math.NaN()), float32(math.Inf(1)), 3,
			math.MaxFloat32, math.SmallestNonzeroFloat32, 100000, -7},
		Range(Int, -8, 8), Range(Int8, -8, 8), Range(Int16, -8, 8), Range(Int32, -8, 8), Range(Int64, -8, 8),
		Range(Uint, 0, 16), Range(Uint8, 240, 256), Range(Uint16, 0, 16), Range(Uint32, 0, 16), Range(Uint64, 0, 16),
	}
	for _, x := range data {
		for _, masked := range []bool{false, true} {
			for _, layout := range []string{"row major", "col major", "transposed", "slice", "vector"} {
				T := New(WithShape(4, 4), WithBacking(x))
				if layout == "col major" {
					T = New(WithShape(4, 4), AsFortran(x))
				}
				if masked {
					require.NoError(t, T.ResetMask(false))
					T.mask[5], T.mask[15] = true, true
				}
				switch layout {
				case "transposed":
					require.NoError(t, T.T())
				case "slice":
					v, err := T.Slice(makeRS(1, 4), makeRS(1, 3))
					require.NoError(t, err)
					T = v.(*Dense)
				case "vector":
					require.NoError(t, T.Reshape(16, 1))
				}

				var want, got bytes.Buffer
				w := csv.NewWriter(&want)
				for i := 0; i < T.Shape()[0]; i++ {
					var record []string
					for j := 0; j < T.Shape()[1]; j++ {
						v, err := T.At(i, j)
						require.NoError(t, err)
						if T.IsMasked() {
							isMasked, err := T.MaskAt(i, j)
							require.NoError(t, err)
							if isMasked {
								v = T.FillValue()
							}
						}
						record = append(record, fmt.Sprintf("%v", v))
					}
					require.NoError(t, w.Write(record))
				}
				w.Flush()
				require.NoError(t, T.WriteCSV(&got))
				assert.Equal(t, want.String(), got.String(), "%v, masked: %v, %s", T.Dtype(), masked, layout)
			}
		}
	}

	// large files are written in chunks
	T := New(WithShape(300, 100), WithBacking(Range(Float64, 0, 30000)))
	var buf bytes.Buffer
	require.NoError(t, T.WriteCSV(&buf))
	read := new(Dense)
	require.NoError(t, read.ReadCSV(&buf))
	assert.True(t, T.Eq(read))

	for _, space := range []int{0, 100000} {
		assert.Error(t, T.WriteCSV(&limitedWriter{space}))
	}
	assert.Error(t, New(WithShape(2, 2), WithBacking(Range(Int, 0, 4))).WriteCSV(&limitedWriter{}))
	assert.Equal(t, io.ErrShortWrite, T.WriteCSV(shortWriter{}))
	assert.Equal(t, io.ErrShortWrite, New(WithShape(2, 2), WithBacking(Range(Int, 0, 4))).WriteCSV(shortWriter{}), "the last chunk")
}

// shortWriter does not write everything, and does not return an error for it.
type shortWriter struct{}

func (shortWriter) Write(p []byte) (int, error) { return len(p) / 2, nil }
