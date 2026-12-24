package tensor

import (
	"encoding/binary"
	"io"
	"reflect"
	"strconv"

	"github.com/pkg/errors"
	"gorgonia.org/tensor/internal/storage"
)

// ioChunk is the number of bytes of elements that are read or written at once.
const ioChunk = 1 << 16

// load replaces t with the tensor that decode reads into an empty tensor. If there is an error, then t does not change. If t is
// a view, then it is not one afterwards, and its parent does not change. Views of t keep the elements from before.
func (t *Dense) load(decode func(loaded *Dense) error) error {
	loaded := &Dense{e: t.e, oe: t.oe} // the flags of t describe its old memory
	if loaded.e == nil {
		loaded.e = StdEng{}
	}
	if err := decode(loaded); err != nil {
		return err
	}
	loaded.maskIsSoft = t.maskIsSoft
	*t = *loaded
	return nil
}

// forEachRowMajor calls fn with the position in memory of every element of t, in row major order.
func (t *Dense) forEachRowMajor(fn func(i int)) {
	if t.o.IsRowMajor() && !t.RequiresIterator() {
		for i := 0; i < t.len(); i++ {
			fn(i)
		}
		return
	}
	it := FlatIteratorFromDense(t)
	for i, err := it.Next(); err == nil; i, err = it.Next() {
		fn(i)
	}
}

// withoutGaps returns a copy of t without gaps between its elements, or t itself if there are none.
//
// The memory between the elements of a view belongs to other elements of its parent, so it is not saved.
func (t *Dense) withoutGaps() (*Dense, error) {
	if t.len() == t.Shape().TotalSize() {
		return t, nil
	}
	src := t
	retVal := New(Of(t.t), WithShape(t.Shape().Clone()...), WithEngine(t.e))
	if t.IsMasked() {
		mask := make([]bool, 0, t.Shape().TotalSize())
		t.forEachRowMajor(func(i int) { mask = append(mask, t.mask[i]) })
		retVal.mask = mask

		src = t.ShallowClone()
		src.mask = nil
	}
	if _, err := copyDenseIter(retVal, src, nil, nil); err != nil {
		return nil, err
	}
	return retVal, nil
}

// writeElements writes the elements of t in row major order, in little endian. Masked elements are replaced by the fill value.
func (t *Dense) writeElements(w io.Writer) error {
	flat := DenseTensor(t)
	mask := rowMajorMask(t)
	if mask != nil || !isRowMajor(t) {
		var err error
		if flat, err = rowMajorScratch(t); err != nil {
			return err
		}
	}
	if mask != nil {
		fill := t.FillValue()
		for i, masked := range mask {
			if masked {
				flat.Set(i, fill)
			}
		}
	}
	return eachChunk(flat.hdr().Raw, t.t, func(elements interface{}) error {
		return binary.Write(w, binary.LittleEndian, elements)
	})
}

// readElements reads all the elements of t.
func (t *Dense) readElements(r io.Reader, bigEndian bool) error {
	var order binary.ByteOrder = binary.LittleEndian
	if bigEndian {
		order = binary.BigEndian
	}
	return eachChunk(t.array.Raw, t.t, func(elements interface{}) error {
		return binary.Read(r, order, elements)
	})
}

// eachChunk calls fn with slices of the elements in raw, that encoding/binary can read and write.
func eachChunk(raw []byte, dt Dtype, fn func(elements interface{}) error) error {
	size := int(dt.Size())
	chunk := ioChunk - ioChunk%size // elements are not split
	for start := 0; start < len(raw); start += chunk {
		end := start + chunk
		if end > len(raw) {
			end = len(raw)
		}
		elements, err := fixedSizeSlice(&storage.Header{Raw: raw[start:end]}, dt.Kind())
		if err != nil {
			return err
		}
		if err = fn(elements); err != nil {
			return errors.Wrapf(err, "Elements from %d to %d", start/size, end/size)
		}
	}
	return nil
}

// fixedSizeSlice returns the elements of h as a slice of a type that has the same size on every computer.
func fixedSizeSlice(h *storage.Header, kind reflect.Kind) (interface{}, error) {
	switch kind {
	case reflect.Int:
		if strconv.IntSize == 32 {
			return h.Int32s(), nil
		}
		return h.Int64s(), nil
	case reflect.Uint:
		if strconv.IntSize == 32 {
			return h.Uint32s(), nil
		}
		return h.Uint64s(), nil
	case reflect.Bool:
		return h.Bools(), nil
	case reflect.Int8:
		return h.Int8s(), nil
	case reflect.Int16:
		return h.Int16s(), nil
	case reflect.Int32:
		return h.Int32s(), nil
	case reflect.Int64:
		return h.Int64s(), nil
	case reflect.Uint8:
		return h.Uint8s(), nil
	case reflect.Uint16:
		return h.Uint16s(), nil
	case reflect.Uint32:
		return h.Uint32s(), nil
	case reflect.Uint64:
		return h.Uint64s(), nil
	case reflect.Float32:
		return h.Float32s(), nil
	case reflect.Float64:
		return h.Float64s(), nil
	case reflect.Complex64:
		return h.Complex64s(), nil
	case reflect.Complex128:
		return h.Complex128s(), nil
	default:
		return nil, errors.Errorf("Unsupported Dtype in npy file: %v", kind)
	}
}
