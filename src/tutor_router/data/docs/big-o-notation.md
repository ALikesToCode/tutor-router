# Big-O notation

Big-O notation describes how the running time or memory use of an algorithm grows as the size of its input, usually called n, grows. It gives an upper bound on the growth rate and ignores constant factors and lower-order terms, so 3n + 5 steps and n steps are both O(n).

Common classes, from fastest to slowest growing, are O(1) constant time, O(log n) logarithmic time, O(n) linear time, O(n log n), O(n^2) quadratic time and O(2^n) exponential time.

Looking up an element of an array by its index takes O(1) time. Binary search on a sorted list takes O(log n) time because each comparison halves the part of the list still to be searched. Linear search through an unsorted list takes O(n) time in the worst case.

Merge sort runs in O(n log n) time in every case, while simple sorts such as bubble sort and insertion sort take O(n^2) time in the worst case. Two nested loops that each run over the whole input usually signal quadratic time. Analyses usually state the worst case, though the average case is also used, for example for hash table lookups.
