"""Minimal workflows with read-only links to preserved reconstruction and skills."""
import sys

# Imported preserved modules must never create caches in the original checkout.
sys.dont_write_bytecode = True
