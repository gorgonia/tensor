package tensor

import (
	"encoding/binary"
	"reflect"

	"github.com/pkg/errors"
	"gorgonia.org/tensor/internal/storage"
)

// serializedData returns the data of the tensor in the form that FBEncode and PBEncode write.
//
// This is the memory of the tensor, except for strings, whose memory only has their addresses. Those are written one after
// the other, each with its length before it.
func (t *Dense) serializedData() ([]byte, error) {
	if t.t == String {
		var retVal []byte
		for _, s := range t.Strings() {
			retVal = binary.AppendUvarint(retVal, uint64(len(s)))
			retVal = append(retVal, s...)
		}
		return retVal, nil
	}
	if storage.HasPointers(t.rtype()) {
		return nil, errors.Errorf(serializedPointers, t.t)
	}
	return t.byteSlice(), nil
}

// setSerializedData is the inverse of serializedData. The memory of the tensor has to be allocated already.
func (t *Dense) setSerializedData(data []byte) error {
	if t.t == String {
		strs := t.Strings()
		for i := range strs {
			length, n := binary.Uvarint(data)
			if n <= 0 || length > uint64(len(data)-n) {
				return errors.Errorf("The serialized data ends or is invalid at string %d of %d", i, len(strs))
			}
			end := n + int(length)
			strs[i] = string(data[n:end])
			data = data[end:]
		}
		if len(data) > 0 {
			return errors.Errorf("The serialized data has %d bytes after the last string", len(data))
		}
		return nil
	}
	if storage.HasPointers(t.rtype()) {
		return errors.Errorf(serializedPointers, t.t)
	}
	copy(t.byteSlice(), data)
	return nil
}

// setSerializedMask sets the mask that was read with the data of t.
func (t *Dense) setSerializedMask(mask []bool) error {
	if len(mask) != t.len() {
		return errors.Errorf("Expected a mask of %d elements. Got %d", t.len(), len(mask))
	}
	t.mask = append([]bool(nil), mask...)
	return nil
}

// sliceOfScalar returns a slice with x as its only element.
func sliceOfScalar(x interface{}) interface{} {
	v := reflect.ValueOf(x)
	retVal := reflect.MakeSlice(reflect.SliceOf(v.Type()), 1, 1)
	retVal.Index(0).Set(v)
	return retVal.Interface()
}
