package execution

// minEightSums is the number of elements from which eightSums is faster than one sum.
const minEightSums = 16

// eightSums adds up the elements of a, except the last ones if their number is not a multiple of eight. It returns the sum and
// the elements that are left.
//
// An addition of floats has to wait for the one before it in the same sum, so eight sums are much faster than one.
func eightSums[T float32 | float64 | complex64 | complex128](a []T) (T, []T) {
	var s0, s1, s2, s3, s4, s5, s6, s7 T
	for len(a) >= 8 {
		s0 += a[0]
		s1 += a[1]
		s2 += a[2]
		s3 += a[3]
		s4 += a[4]
		s5 += a[5]
		s6 += a[6]
		s7 += a[7]
		a = a[8:]
	}
	return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)), a
}
