from setuptools import setup, find_packages
import re, os
import unittest

# Get package name from directory
name = os.path.basename(os.path.dirname(os.path.realpath(__file__)))

# Read version from __init__.py
with open('ABOpt/__init__.py', 'r') as file:
    version = re.search(r'^__version__\s*=\s*[\'"]([^\'"]*)[\'"]',
                        file.read(), re.MULTILINE).group(1)

if not version:
    raise RuntimeError('Cannot find version information')

setup(name             = name,
      version          = version,
      author           = 'Logan Grado',
      author_email     = 'grado@umn.edu',
      description      = 'AB Optimization',
      license          = 'None',
      url              = '',
      packages         = ['ABOpt'],
      install_requires = ['numpy',
                          'scipy',
                          'sklearn'],
      python_requires  = '>3',
      test_suite = 'tests',
)
