#!/bin/bash

PATH_SUFFIX="/home/karasu/app"

if [ ! -d "$PATH_SUFFIX/data/scout_single" ]; then
  echo "Downloading 'Scout-Single' dataset from public github repository (https://github.com/oxhead/scout)..."
  if [ ! -f "$PATH_SUFFIX/data/scout_master.zip" ]; then
    wget -q --show-progress https://github.com/oxhead/scout/archive/refs/heads/master.zip -O $PATH_SUFFIX/data/scout_master.zip
  fi

  mkdir -p $PATH_SUFFIX/data/scout_single
  unzip -q $PATH_SUFFIX/data/scout_master.zip -d $PATH_SUFFIX/data/tmp_extract
  mv $PATH_SUFFIX/data/tmp_extract/scout-master/dataset/osr_single_node/* $PATH_SUFFIX/data/scout_single
  rm -rf  $PATH_SUFFIX/data/tmp_extract
  echo "Finished preparing the 'Scout-Single' dataset."
fi

if [ ! -d "$PATH_SUFFIX/data/scout_multiple" ]; then
  echo "Downloading 'Scout-Multiple' dataset from public github repository (https://github.com/oxhead/scout)..."
  if [ ! -f "$PATH_SUFFIX/data/scout_master.zip" ]; then
    wget -q --show-progress https://github.com/oxhead/scout/archive/refs/heads/master.zip -O $PATH_SUFFIX/data/scout_master.zip
  fi

  mkdir -p $PATH_SUFFIX/data/scout_multiple
  unzip -q $PATH_SUFFIX/data/scout_master.zip -d $PATH_SUFFIX/data/tmp_extract
  mv $PATH_SUFFIX/data/tmp_extract/scout-master/dataset/osr_multiple_nodes/* $PATH_SUFFIX/data/scout_multiple
  rm -rf  $PATH_SUFFIX/data/tmp_extract
  echo "Finished preparing the 'Scout-Multiple' dataset."
fi

if [ ! -d "$PATH_SUFFIX/data/c3o" ]; then
  echo "Downloading 'C3O' dataset from public github repository (https://github.com/dos-group/c3o)..."
  if [ ! -f "$PATH_SUFFIX/data/c3o_master.zip" ]; then
    wget -q --show-progress https://github.com/dos-group/c3o/archive/refs/heads/master.zip -O $PATH_SUFFIX/data/c3o_master.zip
  fi

  mkdir -p $PATH_SUFFIX/data/c3o
  unzip -q $PATH_SUFFIX/data/c3o_master.zip -d $PATH_SUFFIX/data/tmp_extract
  mv $PATH_SUFFIX/data/tmp_extract/c3o-master/data/* $PATH_SUFFIX/data/c3o
  rm -rf  $PATH_SUFFIX/data/tmp_extract
  echo "Finished preparing the 'C3O' dataset."
fi

rm -rf $PATH_SUFFIX/data/scout_master.zip $PATH_SUFFIX/data/c3o_master.zip $PATH_SUFFIX/data/tmp_extract



