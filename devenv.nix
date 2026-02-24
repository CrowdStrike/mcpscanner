{
  pkgs,
  lib,
  config,
  inputs,
  ...
}:
{
  languages.python = {
    enable = true;
    version = "3.13";
    uv = {
      enable = true;
      sync = {
        enable = true;
        allExtras = true;
        groups = [ "dev" ];
      };
    };
  };

  git-hooks.hooks = {
    alejandra.enable = true;
    ruff.enable = true;
    ruff-format.enable = true;
  };
}
