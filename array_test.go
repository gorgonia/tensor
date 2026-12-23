package tensor

import (
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestArray_empty(t *testing.T) {
	assert := assert.New(t)
	for _, dt := range []Dtype{Float64, Float32, Int, Bool, String, Complex128} {
		for _, shape := range []Shape{{0}, {2, 0}, {0, 3}} {
			T := New(Of(dt), WithShape(shape...))
			data := reflect.ValueOf(T.Data())
			assert.Equal(reflect.SliceOf(dt.Type), data.Type(), "%v %v", dt, shape)
			assert.Equal(0, data.Len(), "%v %v", dt, shape)
			assert.True(T.Eq(New(Of(dt), WithShape(shape...))), "%v %v", dt, shape)
		}
	}

	// the random sizes of the makeArray tests are rarely 0
	var f32, f64, unallocated array
	Float32Engine{}.makeArray(&f32, Float32, 0)
	assert.Equal([]float32{}, f32.Data())
	Float64Engine{}.makeArray(&f64, Float64, 0)
	assert.Equal([]float64{}, f64.Data())
	unallocated.t = Float64
	assert.Len(unallocated.Data(), 0)
}
