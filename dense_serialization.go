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

// prepareSerialized sets the type of t, whose shape and strides were read already. It returns an error if the data does not
// fit them, so that damaged data does not allocate too much memory, and does not lead to panics later.
func (t *Dense) prepareSerialized(typ string, data []byte) error {
	for _, dt := range allTypes.set {
		if dt.String() == typ {
			t.t = dt
			break
		}
	}
	if t.t == (Dtype{}) {
		return errors.Errorf("Unknown Dtype %q. Call Register with it before loading the tensor", typ)
	}

	if t.t == String {
		// there is at least one byte for each string
		size, err := sizeWithin(t.shape, len(data))
		if err != nil {
			return err
		}
		return t.checkSerializedStrides(size)
	}
	elemSize := int(t.t.Size())
	if elemSize == 0 {
		return errors.Errorf(unsupportedDtype, t.t, "loading")
	}
	size, err := sizeWithin(t.shape, len(data)/elemSize)
	if err != nil {
		return err
	}
	if size*elemSize != len(data) {
		return errors.Errorf("Expected %d bytes of data for the shape %v. Got %d", size*elemSize, t.shape, len(data))
	}
	return t.checkSerializedStrides(size)
}

// checkSerializedStrides returns an error if the strides that were read lead to elements that are not in the data.
func (t *Dense) checkSerializedStrides(size int) error {
	if len(t.strides) == 1 && t.shape.IsVector() && len(t.shape) > 1 {
		t.strides = t.AP.calcStrides() // older versions wrote a single stride for vectors like (5, 1)
	}
	if t.shape.IsScalar() || size == 0 {
		return nil
	}
	if len(t.strides) != len(t.shape) {
		return errors.Errorf("Expected %d strides for the shape %v. Got %v", len(t.shape), t.shape, t.strides)
	}
	last := size - 1
	for i, d := range t.shape {
		if d == 1 {
			continue
		}
		if t.strides[i] <= 0 || t.strides[i] > last/(d-1) {
			return errors.Errorf("The strides %v are not valid for the shape %v", t.strides, t.shape)
		}
		last -= t.strides[i] * (d - 1)
	}
	return nil
}

// sizeWithin returns the number of elements of a shape, or an error if there are more than max of them.
func sizeWithin(s Shape, max int) (int, error) {
	size := 1
	for _, d := range s {
		if d < 0 {
			return 0, errors.Errorf("The shape %v has a negative size", s)
		}
		if d == 0 {
			size = 0
		}
	}
	for _, d := range s {
		if size > 0 && d > max/size {
			return 0, errors.Errorf("There is not enough data for the shape %v", s)
		}
		size *= d
	}
	if size > max {
		return 0, errors.Errorf("There is not enough data for the shape %v", s)
	}
	return size, nil
}
