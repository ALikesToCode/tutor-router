# Hash tables

A hash table stores key-value pairs so that values can be found quickly by key. A hash function turns each key into a number, and that number picks the bucket, or slot, where the pair is stored.

On average, inserting, finding and deleting a key in a hash table take O(1) time, which is why hash tables are used for dictionaries, sets and caches. In the worst case, when many keys land in the same bucket, operations can degrade to O(n).

Two different keys can hash to the same bucket; this is called a collision. Separate chaining handles collisions by keeping a small list in each bucket, while open addressing looks for another free slot in the table, for example by probing the next slots in order.

The load factor is the number of stored entries divided by the number of buckets. When it grows too large, the table is resized, usually by roughly doubling its size and reinserting every entry. Python's dict and set types are hash tables, which is why their keys must be hashable, such as strings, numbers and tuples of hashable values, and why lists cannot be dict keys.
