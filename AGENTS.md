# Development rules

- When integrating a feature branch, rebase it onto the latest target branch. From the target branch, run `git merge --ff-only <feature-branch>`. For parallel worktrees, repeat this sequence one branch at a time.
- Keep documentation minimal. Update the relevant existing document when behavior or usage changes. Create a new document only when requested.
- Before calling a change complete, run the smallest check that exercises the changed behavior and report the result.
- When comparing performance, use the same hardware, model, precision, and request trace unless one of them is the variable under study.
