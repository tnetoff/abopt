# ABOpt Developer's Guide
###### Written by Logan Grado
A quck guide to ABOpt development.

## Introduction

When working on a project with multiple people, things can get messy fast. In order to avoid some problems before they begin, there's a few things we should all adhear to.

1. [Feature-Branch Workflow (see below)](# Feature-Branch Workflow)
2. Python3 and Virtual Environments  

   Using a virtual environment allows for development without being inturrupted by other outside packages. While you almost certainly can get away without it, it'll make your life easier in the future.
3. Coding Best Practices  
   When it comes to making your code readable and usable, three things make all the difference:  
   - Comments - Use them!
   - Docstrings - Your docstrings should explain how to use each function or class. If you comment them properly, down the road we can automatically generate an internal API reference.
      - [Numpy Docstring Guide](https://github.com/numpy/numpy/blob/master/doc/HOWTO_DOCUMENT.rst.txt)
      - [NumPy Docstring example](http://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_numpy.html)
   - [PEP-8](https://www.python.org/dev/peps/pep-0008/) - Adhearing (even loosely) to PEP-8 can make code so much easier to read

## Feature-Branch Workflow

In order to keep the central GitHub repo organized and easy to use, we (mostly) adhear to the [Feature-Branch Workflow](https://www.atlassian.com/git/tutorials/comparing-workflows/feature-branch-workflow). This workflow has a central `master` branch, which representes the official project history. Instead of committing directly to `master` and then pushing, developers should create and work on `feature` branches

Branches:
- **Master**: The `master` branch is the official project history, and only contains working features. Features/fixes/etc should be developed in their own branches and merged when complete.

- **Features**: Every time you want to work on a new feature/fix/whatever, make a new branch with a descriptive name. After work on your branch is complete, you can make a pull request and it can be merged into `master`.  
  - Feature branches should have descriptive names. Ex: `feat/hyperpara_learn` or `fix/data_structures`

## Getting Started
ABOpt is written for Python3, using TensorFlow. In order to ensure compatability, it is a good idea to work in a virtual envrionment. This ensures that you do not have conflicts with other installed packages, and also gives greater control over the development environment.

### Software Prerequisites
> For now, I'm writing this for OSX, because thats what I use.
  
1. Install Homebrew:  
   
   ```shell
   /usr/bin/ruby -e "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/master/install)"
   ```

2. Install Git and wget: 

   ```shell
   brew install git
   brew install wget
   ```
   
3. Python & PIP:

   First, you must install Python and PIP. OSX ships with a system installation of Python, but to keep things clean and separate, we will install a fresh version of Python using Homebrew. 

   ```shell
   brew install python3
   wget -P /tmp https://bootstrap.pypa.io/get-pip.py
   python3 /tmp/get-pip.py
   ```
   
   This will create a fresh Python3 and PIP installation in `/usr/local/bin/`. **To use this installation, use the command `python3` and `pip3`.** 
   
     > **NOTE:** Avoid Anaconda or other pre-packaged Python installations. They come bloated with tons of extra packages that can disrupt development!
     
4. Install virtualenv:  

   Virtualenv is a great tool for creating isolated python environments. 
   
   ```shell
   pip3 install virtualenv
   ```
   
### Installing ABOpt

2. Clone the repository:  

   ```shell
   cd ~/Projects
   git clone https://github.umn.edu/grado/ABOpt.git
   ```
   You should be prompted for your GitHub username and password. This will create the directory `~/Projects/ABOpt/`, and will create a local copy of the `master` branch.


1. Create and activate your virtualenv  
Since ABOpt is designed as a package, imports wont work properly unless it is installed. In order to keep things clean, install ABOpt in its own virtual environment. 

   ```shell
   cd ABOpt                             # CD into the repo
   virtualenv pyenv3                    # Create a virtualenv
   activate pyenv3/source/bin/activate  # Activate the virtualenv
   ```
       
   **Note:** Whenever you work on ABOpt, be sure to activate this virtual environment. When you are done, you can deactivate the virtualenv with `deactivate`.
   
3. Install ABOpt

   ```shell
   pip3 install -e ./
   ```
   
Thats it!

## Windows
### Git for Windows (GitBash)

1. Download and install [Git for Windows](https://gitforwindows.org/).

Git for Windows comes with **GitBash**. GitBash acts like a regular bash shell, from which you can use `git`.
* You can use `git` from the windows command prompt, but the command prompt can be awkward to use

### Install Python

1. Download and install [Python3 for Windows here](https://www.python.org/downloads/windows/).  
    Make sure you install the 64 bit version. Direct link to [Python 3.6.5 64bit](https://www.python.org/ftp/python/3.6.5/python-3.6.5-amd64.exe).
1. Run the installer  
   * Be sure to check the box 'Add to path' so you can launch it from the command prompt.

### Open GitBash, and continue with installation
1. Pip install `virtualenv`
2. Continue with [ABOpt installation](#installing abopt)
     * Activate Virtual Environemnts is slightly different on Windows:  

   A few differences:  
    
     * From gitbash: `source pyenv/Scripts/activate`
     * From the Command Prompt: `pyenv\Scripts\activate`

## Spyder

[Spyder](https://pythonhosted.org/spyder/) is a Python IDE that you may find useful. If you `pip install spyder` in your python virtual environment, then it will launch with that virtual environment as the interpreter, and all your installed packages will be available to you.

1. Install
   
   ```shell
   pip install spyder
   ```
   
2. Run
   
   * Windows: `spyder3.exe`
   * OSX/Unix: `spyder`
