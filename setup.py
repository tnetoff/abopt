from setuptools import setup, find_packages

setup(name             = 'ABOpt',
      version          = '0.1.0',
      author           = 'Logan Grado',
      author_email     = 'grado@umn.edu',
      description      = 'AB Optimization',
      license          = '',
      url              = '',
      packages         = ['ABOpt'],
      install_requires = ['numpy',
                          'tensorflow'],
)
