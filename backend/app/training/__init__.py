"""Character adapter training: dataset plans, runs, the trainer and checkpoint choice.

Everything a run writes stays under the project's own gitignored model folders;
see `storage`. Torch is imported only inside the trainer and probe functions.
"""
