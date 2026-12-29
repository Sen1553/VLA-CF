const {label}=require('./cheese.cjs')
const defs=`<linearGradient id="red" x1=".01" y1=".32" x2=".98" y2=".58">
<stop stop-color="#c62a16"/><stop offset=".16" stop-color="#da3619"/><stop offset=".53" stop-color="#ed4214"/><stop offset=".83" stop-color="#d6300d"/><stop offset="1" stop-color="#b7240e"/></linearGradient>
<linearGradient id="scarlet" x2="0" y2="1"><stop stop-color="#ff9214" stop-opacity=".25"/><stop offset=".5" stop-color="#bf2206" stop-opacity=".05"/><stop offset="1" stop-color="#910d0e" stop-opacity=".25"/></linearGradient>
<linearGradient id="sky" x1=".88" y1=".17" x2=".12" y2="1"><stop stop-color="#357dbe"/><stop offset=".47" stop-color="#5499d6"/><stop offset="1" stop-color="#337ac0"/></linearGradient>
<linearGradient id="porcelain" x1="0" y1=".28" x2="1" y2=".76"><stop stop-color="#fffefa"/><stop offset="1" stop-color="#e3e6ef"/></linearGradient>
<linearGradient id="black" x1=".03" y1=".07" x2=".7" y2="1"><stop stop-color="#2c2630"/><stop offset=".54" stop-color="#0d0b10"/><stop offset="1" stop-color="#16101a"/></linearGradient>
<linearGradient id="ivory" x2=".06" y2="1"><stop stop-color="#fff4bc"/><stop offset="1" stop-color="#ffedac"/></linearGradient>
<linearGradient id="gold" x2=".25" y2="1"><stop stop-color="#ffe83a"/><stop offset="1" stop-color="#ffcf06"/></linearGradient>
<radialGradient id="iris" cx=".38" cy=".35" r=".64"><stop stop-color="#66646a"/><stop offset=".56" stop-color="#2c282f"/><stop offset="1" stop-color="#121118"/></radialGradient>`
const farm=`<path d="M0 0H76V16H16V64H76V80H16V151H0Z
M69 151L126 0H145L203 151H186L168 104H103L86 151ZM109 89H162L135 17Z
M211 151V0H253C290 0 307 20 307 48C307 71 292 91 270 94L307 151H288L243 79H254C278 79 291 68 291 48C291 27 278 16 254 16H227V151Z
M322 151V0H347L396 128L445 0H470V151H454V20L403 151H389L338 20V151Z" fill-rule="evenodd"/>`
const fresh=`<path d="M0 0H70V15H15V62H70V77H15V146H0Z
M83 146V0H124C158 0 175 18 175 45C175 68 163 86 141 91L176 146H158L115 76H126C147 76 159 65 159 46C159 26 147 15 124 15H99V146Z
M190 0H266V15H206V62H266V77H206V131H266V146H190Z
M354 37H338C337 19 328 12 316 12C302 12 294 21 294 34C294 66 358 52 358 105C358 133 341 149 315 149C290 149 276 133 275 105H291C292 127 301 134 316 134C332 134 342 124 342 106C342 67 278 86 278 35C278 12 294 -3 316 -3C338 -3 353 12 354 37Z
M370 0H386V62H454V0H470V146H454V77H386V146H370Z"/>`
const freshpair=`<g fill="url(#gold)">${farm}<g transform="translate(0 161)">${fresh}</g></g>`
const name=`<path fill-rule="evenodd" fill="url(#ivory)" d="
M0 0H40C72 0 89 17 89 42C89 55 83 65 74 72C91 79 99 92 99 112C99 143 78 162 47 162H0Z
M31 29V64H41C53 64 59 57 59 47C59 35 51 29 41 29Z
M31 90V133H45C59 133 67 126 67 112C67 98 58 90 43 90Z
M112 0H144V103C144 125 151 133 164 133C177 133 184 125 184 103V0H216V105C216 144 199 165 164 165C129 165 112 144 112 105Z
M229 0H319V30H290V162H258V30H229Z
M332 0H422V30H393V162H361V30H332Z
M437 0H524V30H469V64H524V94H469V132H524V162H437Z
M540 0H590C627 0 648 20 648 52C648 77 635 93 612 101L650 162H611L572 95V162H540Z
M572 29V76H589C606 76 616 68 616 52C616 37 606 29 589 29Z"/>`
const cow=`<path fill="url(#porcelain)" d="M1088 158C1048 121 997 111 948 99C914 46 856 20 817 56Q795 76 786 106Q748 116 721 177Q687 201 655 234C615 248 594 259 598 295C601 330 624 355 671 349Q646 383 699 375Q727 379 757 363Q801 407 867 401L1088 451Z"/>
<path d="M1082 191C1042 203 1047 258 1023 265C1009 269 997 221 988 235C979 248 982 303 975 310Q973 313 962 310C953 307 969 414 947 414C924 414 922 273 908 273C893 273 911 362 864 401Q879 440 929 460Q955 511 965 556H1088Z" fill="url(#black)"/>
<path d="M1086 427C1040 446 1036 383 1033 412C1031 433 1032 448 1011 435C995 425 1001 525 1027 529C1054 534 1030 486 1078 491Z" fill="url(#porcelain)"/>
<path d="M924 190C910 202 886 182 898 141C914 91 982 36 1021 42C1049 45 1038 130 1010 160C983 188 948 160 924 190Z" fill="url(#black)"/>
<circle cx="777" cy="194" r="21.3" fill="url(#iris)"/><circle cx="769.7" cy="190.3" r="7.2" fill="#fff"/>
<path d="M628 260C607 264 606 300 628 305Z" fill="#252029"/>`
const planks=[-13,112,238,365,493].map(y=>`<path d="M0 ${y}h725v126H0z" fill="url(#scarlet)"/><path d="M0 ${y-6}h725v13H0z" fill="#9f1908" opacity=".37"/>`).join('')
const top=`<rect width="1100" height="570" fill="url(#red)"/>${planks}<path d="M714 19H1094V560H714Z" fill="url(#sky)"/>
<g transform="translate(92 47)" aria-label="Farm Fresh">${freshpair}</g>
<g transform="translate(46 373)" aria-label="Butter">${name}</g>
<g aria-label="Dairy cow">${cow}</g>
<g aria-label="Unsalted, 2 Sticks">${label('unsalt',734,460,193,35,'#fff')}${label('sticks',734,504,130,33,'#fff')}</g>`
module.exports={defs,top,name,freshpair,farm,fresh};

