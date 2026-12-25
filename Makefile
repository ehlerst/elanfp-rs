PREFIX ?= /usr
DESTDIR ?=

.PHONY: build test install install-pam uninstall clean

build:
	cargo build --release

test:
	cargo test --release

install: build
	install -Dm755 target/release/elanfp-rs "$(DESTDIR)$(PREFIX)/bin/elanfp-rs"
	install -Dm755 dist/launch "$(DESTDIR)$(PREFIX)/lib/elanfp-rs/launch"
	install -Dm644 dist/fprintd-elanfp-rs.conf "$(DESTDIR)$(PREFIX)/lib/systemd/system/fprintd.service.d/elanfp-rs.conf"
	install -Dm644 dist/50-elan-fingerprint.rules "$(DESTDIR)/etc/udev/rules.d/50-elan-fingerprint.rules"
	@if [ -z "$(DESTDIR)" ]; then \
		udevadm control --reload-rules || true; \
		udevadm trigger --action=add --subsystem-match=usb --attr-match=idVendor=04f3 --attr-match=idProduct=0903 || true; \
		systemctl daemon-reload || true; \
		systemctl stop fprintd.service 2>/dev/null || true; \
	fi

install-pam:
	install -Dm644 dist/pam/sudo-elanfp-rs "$(DESTDIR)/etc/pam.d/sudo-elanfp-rs"
	install -Dm644 dist/pam/polkit-1 "$(DESTDIR)/etc/pam.d/polkit-1"
	install -dm750 "$(DESTDIR)/etc/sudoers.d"
	install -m440 dist/pam/sudoers-elanfp-rs "$(DESTDIR)/etc/sudoers.d/50-elanfp-rs"

uninstall:
	rm -f "$(DESTDIR)$(PREFIX)/bin/elanfp-rs"
	rm -rf "$(DESTDIR)$(PREFIX)/lib/elanfp-rs"
	rm -f "$(DESTDIR)$(PREFIX)/lib/systemd/system/fprintd.service.d/elanfp-rs.conf"
	rm -f "$(DESTDIR)/etc/udev/rules.d/50-elan-fingerprint.rules"
	rm -f "$(DESTDIR)/etc/pam.d/sudo-elanfp-rs"
	rm -f "$(DESTDIR)/etc/pam.d/polkit-1"
	rm -f "$(DESTDIR)/etc/sudoers.d/50-elanfp-rs"
	@if [ -z "$(DESTDIR)" ]; then \
		udevadm control --reload-rules || true; \
		systemctl daemon-reload || true; \
		systemctl stop fprintd.service 2>/dev/null || true; \
	fi

clean:
	cargo clean
