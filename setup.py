from setuptools import setup, find_packages
import re
import unittest

# Read version from __init__.py
with open('ABOpt/__init__.py', 'r') as file:
    version = re.search(r'^__version__\s*=\s*[\'"]([^\'"]*)[\'"]',
                        file.read(), re.MULTILINE).group(1)

if not version:
    raise RuntimeError('Cannot find version information')

setup(name             = 'ABOpt',
      version          = version,
      author           = 'Logan Grado',
      author_email     = 'grado@umn.edu',
      description      = 'AB Optimization',
      license          = '',
      url              = '',
      packages         = ['ABOpt'],
      install_requires = ['numpy',
                          'scipy',
                          'sklearn'],
      python_requires  = '>3',
      test_suite = 'tests',
)
