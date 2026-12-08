# Recursion

Recursion is a programming technique in which a function solves a problem by calling itself on smaller versions of the same problem. Every recursive function needs a base case, which is answered directly, and a recursive case, which reduces the problem and calls the function again.

The factorial function is a classic example: the factorial of 0 is 1 (the base case), and the factorial of n is n times the factorial of n - 1 (the recursive case). Without a base case, or if the recursive case never reaches it, the calls never stop.

Each call waits on the call stack until the call it made returns. Very deep recursion can exhaust the stack and cause a stack overflow; Python guards against this with a default recursion limit of 1000 calls and raises a RecursionError when it is exceeded.

A naive recursive Fibonacci function recomputes the same values many times and takes exponential time. Memoization, which stores results that were already computed, makes it run in linear time. Any recursive algorithm can also be rewritten as a loop, sometimes with an explicit stack.
