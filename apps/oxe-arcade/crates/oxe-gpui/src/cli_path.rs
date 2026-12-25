//! Per-user Terminal integration. Never replace a user's own executable or profile link.
use crate::client::Result;
use std::{
    fs,
    io::{ErrorKind, Write},
    os::unix::fs::{MetadataExt, symlink},
    path::{Path, PathBuf},
};

const BUNDLE: &str = "OXE Arcade.app/Contents/MacOS/oxe";
const BLOCK: &str = r#"# >>> OXE Arcade PATH >>>
case ":${PATH:-}:" in
    *:"$HOME/.local/bin":*) ;;
    *) export PATH="$HOME/.local/bin${PATH:+:$PATH}" ;;
esac
# <<< OXE Arcade PATH <<<
"#;

fn home() -> Result<PathBuf> {
    std::env::home_dir()
        .filter(|p| p.is_absolute())
        .ok_or_else(|| "Home directory unavailable".into())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Status {
    #[default]
    NotInstalled,
    LinkedNeedsPath,
    Installed,
}

fn has_block(text: &str) -> bool {
    text.find(BLOCK)
        .is_some_and(|i| i == 0 || text[..i].ends_with('\n'))
}

fn profile_has_block(path: &Path, required: bool) -> bool {
    match path.symlink_metadata() {
        Ok(m) if m.is_file() && m.nlink() == 1 && m.len() <= 1 << 20 => {
            fs::read_to_string(path).is_ok_and(|text| has_block(&text))
        }
        Ok(_) => false,
        Err(e) if e.kind() == ErrorKind::NotFound => !required,
        Err(_) => false,
    }
}

fn path_integrated(home: &Path, on_path: bool) -> bool {
    on_path
        || (profile_has_block(&home.join(".zprofile"), true)
            && profile_has_block(&home.join(".bash_profile"), false))
}

fn status_for(home: &Path, exe: &Path, on_path: bool, manage_profiles: bool) -> Status {
    if !managed(&home.join(".local/bin/oxe"), exe) {
        return Status::NotInstalled;
    }
    if !manage_profiles || path_integrated(home, on_path) {
        Status::Installed
    } else {
        Status::LinkedNeedsPath
    }
}

pub fn status() -> Status {
    let Ok(dir) = home() else {
        return Status::NotInstalled;
    };
    let Ok(exe) = std::env::current_exe() else {
        return Status::NotInstalled;
    };
    let path = std::env::var_os("PATH").unwrap_or_default();
    let on_path = std::env::split_paths(&path).any(|p| p == dir.join(".local/bin"));
    status_for(
        &dir,
        &exe.with_file_name("oxe"),
        on_path,
        !cfg!(target_os = "linux"),
    )
}

fn managed(link: &Path, exe: &Path) -> bool {
    fs::read_link(link).is_ok_and(|target| target == exe)
}

pub fn change(enable: bool) -> Result<()> {
    let home = home()?;
    let exe = std::env::current_exe()?.with_file_name("oxe");
    let path = std::env::var_os("PATH").unwrap_or_default();
    let on_path = std::env::split_paths(&path).any(|p| p == home.join(".local/bin"));
    configure(&home, &exe, enable, on_path)
}

fn configure(home: &Path, exe: &Path, enable: bool, on_path: bool) -> Result<()> {
    configure_with(
        home,
        exe,
        enable,
        on_path,
        !cfg!(target_os = "linux"),
        cfg!(target_os = "macos"),
    )
}

type PreviousProfile = Option<(String, fs::Permissions)>;

fn rollback_install(
    home: &Path,
    link: &Path,
    exe: &Path,
    created_link: bool,
    applied: Vec<(PathBuf, PreviousProfile)>,
) {
    for (path, previous) in applied.into_iter().rev() {
        match previous {
            None => {
                let _ = fs::remove_file(&path);
            }
            Some((old, perms)) => {
                if let Ok(mut tmp) = tempfile::NamedTempFile::new_in(home)
                    && tmp.write_all(old.as_bytes()).is_ok()
                    && tmp.as_file().set_permissions(perms).is_ok()
                {
                    let _ = tmp.persist(&path);
                }
            }
        }
    }
    if created_link && managed(link, exe) {
        let _ = fs::remove_file(link);
    }
}

fn configure_with(
    home: &Path,
    exe: &Path,
    enable: bool,
    on_path: bool,
    manage_profiles: bool,
    enforce_bundle: bool,
) -> Result<()> {
    let bin = home.join(".local/bin");
    let link = bin.join("oxe");
    if enable && !exe.is_file() {
        return Err("The bundled oxe command is missing.".into());
    }
    if enable && enforce_bundle && (!exe.ends_with(BUNDLE) || exe.starts_with("/Volumes")) {
        return Err("Move OXE Arcade.app to Applications first.".into());
    }
    let exists = match link.symlink_metadata() {
        Ok(_) if managed(&link, exe) => true,
        Ok(_) if enable => {
            return Err("An existing ~/.local/bin/oxe belongs to another installation.".into());
        }
        Ok(_) => false,
        Err(e) if e.kind() == ErrorKind::NotFound => false,
        Err(e) => return Err(e.into()),
    };
    // Validate both profiles before changing either. Strip only our exact block.
    let mut edits: Vec<(tempfile::NamedTempFile, PathBuf, PreviousProfile)> = vec![];
    for name in [".zprofile", ".bash_profile"] {
        if !manage_profiles {
            break;
        }
        if enable && on_path {
            break;
        }
        let path = home.join(name);
        let previous = match path.symlink_metadata() {
            Ok(m) if m.is_file() && m.nlink() == 1 && m.len() <= 1 << 20 => {
                Some((fs::read_to_string(&path)?, m.permissions()))
            }
            Ok(_) => {
                return Err(
                    format!("Cannot safely edit {name}. Check its file type and size.").into(),
                );
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                if name == ".bash_profile" || !enable {
                    continue;
                }
                None
            }
            Err(e) => return Err(e.into()),
        };
        let old = previous
            .as_ref()
            .map(|(text, _)| text.as_str())
            .unwrap_or("");
        let mut new = old.to_owned();
        if let Some(i) = old
            .find(BLOCK)
            .filter(|&i| i == 0 || old[..i].ends_with('\n'))
        {
            if enable {
                continue;
            }
            new.replace_range(i..i + BLOCK.len(), "");
        } else if enable {
            if old.contains(">>> OXE Arcade PATH >>>") || old.contains("<<< OXE Arcade PATH <<<") {
                return Err(format!("Check the edited OXE Arcade block in {name}.").into());
            }
            if old.is_empty() || old.ends_with('\n') {
                new.push_str(BLOCK);
            } else {
                new.insert_str(0, BLOCK);
            }
        } else {
            continue;
        }
        let mut tmp = tempfile::NamedTempFile::new_in(home)?;
        tmp.write_all(new.as_bytes())?;
        if let Some((_, mode)) = &previous {
            tmp.as_file().set_permissions(mode.clone())?;
        }
        edits.push((tmp, path, previous));
    }
    let mut created_link = false;
    if enable {
        fs::create_dir_all(&bin)?;
        if !exists {
            symlink(exe, &link)?;
            created_link = true;
        } else if fs::read_link(&link)? != exe {
            return Err("Remove the previous Arcade command first.".into());
        }
    }
    let mut applied: Vec<(PathBuf, PreviousProfile)> = Vec::new();
    let persist_result: Result<()> = (|| {
        for (tmp, path, previous) in edits {
            if let Some((old, _)) = &previous {
                if !path.try_exists()?
                    || !path.symlink_metadata()?.is_file()
                    || fs::read_to_string(&path)? != *old
                {
                    return Err("Shell profile changed. Please try again.".into());
                }
                tmp.persist(&path)?;
            } else {
                tmp.persist_noclobber(&path)?;
            }
            applied.push((path, previous));
        }
        Ok(())
    })();
    if let Err(err) = persist_result {
        if enable {
            rollback_install(home, &link, exe, created_link, applied);
        }
        return Err(err);
    }
    if !enable && exists && managed(&link, exe) {
        fs::remove_file(link)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uninstall_preserves_another_arcade_bundle() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let link = home.join(".local/bin/oxe");
        let other = home.join("Other").join(BUNDLE);
        fs::create_dir_all(link.parent().unwrap()).unwrap();
        symlink(&other, &link).unwrap();
        configure(home, &home.join(BUNDLE), false, true).unwrap();
        assert_eq!(fs::read_link(link).unwrap(), other);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_sibling_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let exe = home.join("bundle/bin/oxe");
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::write(&exe, "").unwrap();
        let link = home.join(".local/bin/oxe");
        configure(home, &exe, true, false).unwrap();
        assert!(managed(&link, &exe));
        assert!(!home.join(".zprofile").exists());
        configure(home, &exe, false, false).unwrap();
        assert!(!link.is_symlink());
    }
    #[cfg(target_os = "macos")]
    #[test]
    fn terminal_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let exe = home.join(BUNDLE);
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::write(&exe, "").unwrap();
        let link = home.join(".local/bin/oxe");
        let profiles = [
            (".zprofile", "export Z=1\n"),
            (".bash_profile", "alias b=true"),
        ];
        for (name, body) in profiles {
            fs::write(home.join(name), body).unwrap();
        }
        for _ in 0..2 {
            configure(home, &exe, true, false).unwrap();
        }
        assert_eq!(fs::read_link(&link).unwrap(), exe);
        for (shell, profile) in [("/bin/zsh", ".zprofile"), ("/bin/bash", ".bash_profile")] {
            let out = std::process::Command::new(shell)
                .env_clear()
                .env("HOME", home)
                .env("PATH", "/usr/bin")
                .args([
                    "-c",
                    r#". "./$1"; . "./$1"; printf %s "$PATH""#,
                    "test",
                    profile,
                ])
                .current_dir(home)
                .output()
                .unwrap();
            assert!(out.status.success());
            assert_eq!(
                String::from_utf8(out.stdout).unwrap(),
                format!("{}/.local/bin:/usr/bin", home.display())
            );
        }
        for (name, _) in profiles {
            assert_eq!(
                fs::read_to_string(home.join(name))
                    .unwrap()
                    .matches(BLOCK)
                    .count(),
                1
            );
        }
        for _ in 0..2 {
            configure(home, &exe, false, true).unwrap();
        }
        assert!(!link.is_symlink());
        for (name, body) in profiles {
            assert_eq!(fs::read_to_string(home.join(name)).unwrap(), body);
        }
    }
    #[test]
    fn leaves_other_installations_and_profiles_alone() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let exe = home.join(BUNDLE);
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::write(&exe, "").unwrap();
        let link = home.join(".local/bin/oxe");
        configure(home, &exe, true, true).unwrap();
        assert!(!home.join(".zprofile").exists());
        configure(home, &exe, false, true).unwrap();
        symlink("/another/oxe", &link).unwrap();
        assert!(configure(home, &exe, true, false).is_err());
        configure(home, &exe, false, false).unwrap();
        assert_eq!(fs::read_link(&link).unwrap(), Path::new("/another/oxe"));
        fs::remove_file(link).unwrap();
        symlink(&exe, home.join(".bash_profile")).unwrap();
        assert_eq!(
            configure(home, &exe, true, false).is_err(),
            cfg!(target_os = "macos")
        );
        assert!(!home.join(".zprofile").exists());
    }

    #[test]
    fn status_separates_symlink_from_shell_path_integration() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let exe = home.join(BUNDLE);
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::write(&exe, "").unwrap();
        let link = home.join(".local/bin/oxe");

        assert_eq!(status_for(home, &exe, false, true), Status::NotInstalled);

        // Symlink created without profile integration (e.g. while PATH happened to include ~/.local/bin).
        configure_with(home, &exe, true, true, true, true).unwrap();
        assert_eq!(status_for(home, &exe, true, true), Status::Installed);
        assert_eq!(status_for(home, &exe, false, true), Status::LinkedNeedsPath);
        assert_eq!(status_for(home, &exe, false, false), Status::Installed);

        // Completing install writes shell PATH block into .zprofile (and existing .bash_profile).
        fs::write(home.join(".bash_profile"), "export B=1\n").unwrap();
        configure_with(home, &exe, true, false, true, true).unwrap();
        assert_eq!(status_for(home, &exe, false, true), Status::Installed);

        // Removing the block from .bash_profile reports PATH setup is still needed.
        fs::write(home.join(".bash_profile"), "export B=1\n").unwrap();
        assert_eq!(status_for(home, &exe, false, true), Status::LinkedNeedsPath);

        // Re-running enable restores .bash_profile without duplicating .zprofile.
        configure_with(home, &exe, true, false, true, true).unwrap();
        assert_eq!(status_for(home, &exe, false, true), Status::Installed);
        assert_eq!(
            fs::read_to_string(home.join(".zprofile"))
                .unwrap()
                .matches(BLOCK)
                .count(),
            1
        );

        // Uninstalling removes symlink and profile blocks cleanly.
        configure_with(home, &exe, false, false, true, true).unwrap();
        assert_eq!(status_for(home, &exe, false, true), Status::NotInstalled);
        assert!(!link.is_symlink());
    }

    #[test]
    fn rollback_removes_newly_created_link_and_profile_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let exe = home.join(BUNDLE);
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::write(&exe, "").unwrap();
        let link = home.join(".local/bin/oxe");
        fs::create_dir_all(link.parent().unwrap()).unwrap();
        symlink(&exe, &link).unwrap();

        let zprofile = home.join(".zprofile");
        let bash_profile = home.join(".bash_profile");
        fs::write(&zprofile, "export Z=1\n").unwrap();
        let old_perms = zprofile.symlink_metadata().unwrap().permissions();
        fs::write(&zprofile, format!("export Z=1\n{BLOCK}")).unwrap();
        fs::write(&bash_profile, BLOCK).unwrap();

        rollback_install(
            home,
            &link,
            &exe,
            true,
            vec![
                (zprofile.clone(), Some(("export Z=1\n".into(), old_perms))),
                (bash_profile.clone(), None),
            ],
        );

        assert!(!link.is_symlink());
        assert_eq!(fs::read_to_string(&zprofile).unwrap(), "export Z=1\n");
        assert!(!bash_profile.exists());
    }
}
