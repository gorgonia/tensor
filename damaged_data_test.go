package tensor

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor/internal/serialization/pb"
)

var codecs = []struct {
	name   string
	encode func(*Dense) ([]byte, error)
	decode func(*Dense, []byte) error
}{
	{"gob", (*Dense).GobEncode, (*Dense).GobDecode},
	{"FlatBuffers", (*Dense).FBEncode, (*Dense).FBDecode},
	{"protobuf", (*Dense).PBEncode, (*Dense).PBDecode},
}

// encodedTensors returns tensors of several types and layouts to encode.
func encodedTensors() []*Dense {
	masked := New(WithShape(3, 4), WithBacking(Range(Int, 0, 12)))
	masked.ResetMask(false)
	masked.mask[3] = true
	return []*Dense{
		New(WithShape(3, 4), WithBacking(Range(Float64, 0, 12))),
		New(WithShape(3, 4), AsFortran(Range(Float32, 0, 12))),
		New(WithShape(5, 1), AsFortran(Range(Int16, 0, 5))),
		New(WithShape(2, 0), Of(Float64)),
		New(WithShape(2, 2), WithBacking([]string{"a", "bc", "", "d"})),
		New(FromScalar(3.0)),
		masked,
	}
}

// checkDecoding fails if decoding panics, or returns a tensor that cannot be used.
func checkDecoding(t *testing.T, codec int, data []byte) {
	c := codecs[codec]
	stage := "decoding"
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("%s: %s %x panicked: %v", c.name, stage, data, r)
		}
	}()
	T := new(Dense)
	if c.decode(T, data) != nil {
		return
	}
	stage = "using the tensor of"
	_ = fmt.Sprint(T)
	it := T.Iterator()
	for i, err := it.Next(); err == nil; i, err = it.Next() {
		T.Get(i)
	}
	if !T.IsScalar() {
		T.Sum(0)
	}
}

func TestDecode_damaged(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for codec, c := range codecs {
		for _, T := range encodedTensors() {
			good, err := c.encode(T)
			require.NoError(t, err)
			for i := 0; i < 1500; i++ {
				data := append([]byte(nil), good...)
				if i%3 == 0 {
					data = data[:r.Intn(len(data))]
				}
				for n := i % 3; n > 0; n-- {
					data[r.Intn(len(data))] = byte(r.Intn(256))
				}
				checkDecoding(t, codec, data)
			}
		}
	}
}

func FuzzDecode(f *testing.F) {
	for codec, c := range codecs {
		for _, T := range encodedTensors() {
			data, err := c.encode(T)
			require.NoError(f, err)
			f.Add(uint8(codec), data)
		}
	}
	f.Fuzz(func(t *testing.T, codec uint8, data []byte) { checkDecoding(t, int(codec)%len(codecs), data) })
}

func TestDecode_unknownType(t *testing.T) {
	type unregistered struct{ X, Y int32 }
	T := New(WithShape(2, 2), WithBacking([]unregistered{{1, 2}, {3, 4}, {5, 6}, {7, 8}}))
	fb, err := T.FBEncode()
	require.NoError(t, err)
	pb, err := T.PBEncode()
	require.NoError(t, err)

	read := New(WithBacking([]int{1, 2}))
	for _, err := range []error{read.FBDecode(fb), read.PBDecode(pb)} {
		if assert.Error(t, err) {
			assert.Contains(t, err.Error(), "Register")
		}
	}
	assert.Equal(t, []int{1, 2}, read.Data(), "an error leaves the tensor as it was")

	defer func(set []Dtype) { allTypes.set = set }(allTypes.set)
	Register(T.Dtype())
	require.NoError(t, read.FBDecode(fb))
	assert.True(t, T.Eq(read))
	read = new(Dense)
	require.NoError(t, read.PBDecode(pb))
	assert.True(t, T.Eq(read))
}

// Older versions wrote column-major vectors with a single stride.
func TestPBDecode_singleStride(t *testing.T) {
	T := New(WithShape(5, 1), AsFortran(Range(Int16, 0, 5)))
	data, err := T.PBEncode()
	require.NoError(t, err)
	var old pb.MaskedDense
	require.NoError(t, old.Unmarshal(data))
	old.Strides = old.Strides[:1]
	data, err = old.Marshal()
	require.NoError(t, err)

	read := new(Dense)
	require.NoError(t, read.PBDecode(data))
	assert.Equal(t, T.Strides(), read.Strides())
	assert.True(t, T.Eq(read))
}

func TestDtype_Format(t *testing.T) {
	assert.Equal(t, "float64", fmt.Sprintf("%v", Float64))
	assert.Equal(t, "[]int", fmt.Sprintf("%v", New(WithBacking([][]int{{1}, nil})).Dtype()))
	assert.Equal(t, "<nil>", fmt.Sprintf("%v", Dtype{}))
}

// Each of these is damaged in one place, and has to be an error.
func TestPBDecode_invalid(t *testing.T) {
	const huge = math.MaxInt32
	valid := func() pb.MaskedDense {
		T := New(WithShape(2, 3), WithBacking(Range(Int16, 0, 6)))
		T.ResetMask(false)
		data, err := T.PBEncode()
		require.NoError(t, err)
		var retVal pb.MaskedDense
		require.NoError(t, retVal.Unmarshal(data))
		return retVal
	}
	for name, damage := range map[string]func(d *pb.MaskedDense){
		"negative size":      func(d *pb.MaskedDense) { d.Shape[0] = -2 },
		"two negative sizes": func(d *pb.MaskedDense) { d.Shape[0], d.Shape[1] = -2, -3 },
		"negative and empty": func(d *pb.MaskedDense) { d.Shape[0], d.Shape[1], d.Data, d.Mask = 0, -3, nil, nil },
		"larger shape":       func(d *pb.MaskedDense) { d.Shape[0] = 3 },
		"smaller shape":      func(d *pb.MaskedDense) { d.Shape[0] = 1 },
		"empty shape":        func(d *pb.MaskedDense) { d.Shape[0] = 0 },
		"huge shape":         func(d *pb.MaskedDense) { d.Shape = []int32{huge, huge} },
		"size that overflows": func(d *pb.MaskedDense) { // to 0
			d.Shape, d.Strides, d.Data, d.Mask = []int32{1 << 16, 1 << 16, 1 << 16, 1 << 16}, []int32{1, 1, 1, 1}, nil, nil
		},
		"no data":              func(d *pb.MaskedDense) { d.Data = nil },
		"half an element":      func(d *pb.MaskedDense) { d.Data = d.Data[:11] },
		"additional byte":      func(d *pb.MaskedDense) { d.Data = append(d.Data, 0) },
		"zero stride":          func(d *pb.MaskedDense) { d.Strides[1] = 0 },
		"negative stride":      func(d *pb.MaskedDense) { d.Strides[0] = -3 },
		"stride past the end":  func(d *pb.MaskedDense) { d.Strides[0] = 4 },
		"huge stride":          func(d *pb.MaskedDense) { d.Strides[1] = huge },
		"one stride":           func(d *pb.MaskedDense) { d.Strides = d.Strides[:1] },
		"three strides":        func(d *pb.MaskedDense) { d.Strides = append(d.Strides, 1) },
		"type of another size": func(d *pb.MaskedDense) { d.Type = "float64" },
		"unknown type":         func(d *pb.MaskedDense) { d.Type = "int17" },
		"strings":              func(d *pb.MaskedDense) { d.Type = "string"; d.Data = d.Data[:5] },
		"short mask":           func(d *pb.MaskedDense) { d.Mask = d.Mask[:5] },
	} {
		d := valid()
		damage(&d)
		data, err := d.Marshal()
		require.NoError(t, err)
		read := New(WithBacking([]int{1, 2}))
		assert.Error(t, read.PBDecode(data), name)
		assert.Equal(t, []int{1, 2}, read.Data(), name)
	}

	d := valid()
	data, err := d.Marshal()
	require.NoError(t, err)
	require.NoError(t, new(Dense).PBDecode(data), "without damage")
}
