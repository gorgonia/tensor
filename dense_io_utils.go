package tensor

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
